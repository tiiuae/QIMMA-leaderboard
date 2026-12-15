#!/usr/bin/env python3
"""Run QIMMA's LM Evaluation Harness benchmarks (leaderboard v2) on one model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from datetime import datetime
import time
from typing import Any


# Leaderboard v2. qimma_medarabiq already contains fib_no_choices (LLM judge),
# and 3LM STEM is no longer part of the leaderboard.
QIMMA_TASKS = (
    "qimma_arabculture",
    "qimma_arabicmmlu",
    "qimma_aradice_culture",
    "qimma_aratrust",
    "qimma_gat",
    "qimma_medarabench",
    "qimma_medarabiq",
    "qimma_palmx",
    "qimma_arablegaleval",
    "qimma_mizan",
    "qimma_alyah",
)

GIB = 1024**3
QIMMA_MAX_MODEL_LEN = 8192


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run QIMMA's LM Evaluation Harness benchmarks (leaderboard v2).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-path", required=True, type=Path)
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--tasks",
        nargs="+",
        metavar="TASK",
        help=(
            "Tasks to evaluate. Accepts space-separated names, comma-separated "
            "names, or both. Defaults to the QIMMA task list configured in this file."
        ),
    )
    parser.add_argument(
        "--hosted-on",
        default="hf",
        choices=("hf", "local", "openrouter"),
        help="hf/local use vLLM; openrouter uses its chat-completions API",
    )
    parser.add_argument(
        "--num-concurrent",
        type=int,
        default=14,
        help="Maximum concurrent requests when using OpenRouter",
    )
    parser.add_argument(
        "--use-chat-template",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--think-end-token",
        default="</think>",
        help="Closing delimiter emitted when the model finishes reasoning",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the inferred configuration and command without running it",
    )
    parser.add_argument(
        "--use-cache",
        metavar="PATH",
        help=(
            "lm-eval response cache (sqlite, saved per answer): a rerun only "
            "requests what is not answered yet. Recommended for OpenRouter."
        ),
    )
    parser.add_argument(
        "--batch-size",
        help=(
            "lm-eval batch size for vLLM (default auto: all requests at once). "
            "With --use-cache, a number N saves answers every N requests, so a "
            "preempted run resumes instead of starting over."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Evaluate only the first N documents of each task (pilot runs)",
    )
    return parser.parse_args()


def selected_tasks(values: list[str] | None) -> tuple[str, ...]:
    if values is None:
        return QIMMA_TASKS
    tasks = tuple(
        task.strip()
        for value in values
        for task in value.split(",")
        if task.strip()
    )
    if not tasks:
        raise RuntimeError("--tasks must contain at least one task name")
    return tasks


def run_output(command: list[str]) -> str:
    try:
        return subprocess.run(
            command,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ).stdout
    except FileNotFoundError as exc:
        raise RuntimeError(f"Required command not found: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or exc.stdout.strip()
        raise RuntimeError(f"{' '.join(command)} failed: {detail}") from exc


def visible_gpu_filter() -> set[str] | None:
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not value or value.strip() in {"-1", "NoDevFiles"}:
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def available_gpus() -> list[dict[str, int | str]]:
    output = run_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ]
    )
    allowed = visible_gpu_filter()
    gpus: list[dict[str, int | str]] = []
    for line in output.splitlines():
        index, uuid, total, free = (part.strip() for part in line.split(","))
        if allowed is not None and index not in allowed and uuid not in allowed:
            continue
        total_bytes = int(total) * 1024**2
        free_bytes = int(free) * 1024**2
        # Avoid GPUs already materially occupied by another job.
        if free_bytes >= 4 * GIB and free_bytes / total_bytes >= 0.85:
            gpus.append(
                {
                    "index": index,
                    "total": total_bytes,
                    "free": free_bytes,
                }
            )
    if not gpus:
        raise RuntimeError("No sufficiently free GPUs found (requires at least 85% free VRAM)")
    return gpus


def load_config(model: str, local_only: bool) -> Any | None:
    try:
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(
            model,
            trust_remote_code=True,
            local_files_only=local_only,
        )
    except Exception as exc:  # Configuration is useful but not mandatory.
        print(f"Warning: could not load model config: {exc}", file=sys.stderr)
        return None


def dtype_bytes(config: Any | None) -> int:
    dtype = str(
        getattr(config, "torch_dtype", None)
        or getattr(config, "dtype", None)
        or "float16"
    ).lower()
    if "float32" in dtype or dtype.endswith("fp32"):
        return 4
    if "int8" in dtype or "float8" in dtype:
        return 1
    return 2


def local_weight_bytes(model_dir: Path) -> int | None:
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = model_dir / index_name
        if index_path.is_file():
            try:
                total = json.loads(index_path.read_text()).get("metadata", {}).get("total_size")
                if total:
                    return int(total)
            except (OSError, ValueError, TypeError):
                pass
    files = list(model_dir.glob("*.safetensors")) or list(model_dir.glob("pytorch_model*.bin"))
    return sum(path.stat().st_size for path in files) or None


def hf_weight_bytes(model: str, config: Any | None) -> int | None:
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(model, files_metadata=True)
        # The checkpoint's size on disk first. Parameter count x torch_dtype
        # doubled FP8 checkpoints, whose config says bfloat16 (DeepSeek-V4.1-
        # Flash: 510 GB of files counted as 1.4 TB), so models that fit one
        # node were refused.
        siblings = getattr(info, "siblings", []) or []
        sizes = [
            int(item.size)
            for item in siblings
            if item.rfilename.endswith(".safetensors") and item.size
        ] or [
            int(item.size)
            for item in siblings
            if item.rfilename.endswith(".bin") and item.size
        ]
        if sizes:
            return sum(sizes)
        safetensors = getattr(info, "safetensors", None)
        parameter_count = getattr(safetensors, "total", None)
        return int(parameter_count) * dtype_bytes(config) if parameter_count else None
    except Exception as exc:
        print(f"Warning: could not inspect Hugging Face model size: {exc}", file=sys.stderr)
        return None


def attention_heads(config: Any | None) -> int | None:
    for name in ("num_attention_heads", "n_head", "num_heads"):
        value = getattr(config, name, None) if config is not None else None
        if isinstance(value, int) and value > 0:
            return value
    return None


def supported_max_model_len(config: Any | None) -> int | None:
    """Return the model's declared context length, capped for QIMMA."""
    configs = (config, getattr(config, "text_config", None))
    attribute_names = (
        "max_position_embeddings",
        "n_positions",
        "max_sequence_length",
        "seq_length",
        "model_max_length",
    )
    lengths = [
        value
        for candidate in configs
        if candidate is not None
        for name in attribute_names
        if isinstance((value := getattr(candidate, name, None)), int)
        and 0 < value < 10**9
    ]
    return min(*lengths, QIMMA_MAX_MODEL_LEN) if lengths else None


def infer_parallelism(
    gpus: list[dict[str, int | str]], weight_bytes: int | None, heads: int | None
) -> tuple[int, int]:
    gpu_count = len(gpus)
    candidates = [
        tp
        for tp in range(1, gpu_count + 1)
        if gpu_count % tp == 0 and (heads is None or heads % tp == 0)
    ]
    if not candidates:
        raise RuntimeError("No valid TP size divides both the GPU count and attention heads")
    if weight_bytes is None:
        print("Warning: model size is unknown; conservatively using all GPUs for TP", file=sys.stderr)
        return candidates[-1], 1

    # Allow ~25% overhead for non-weight allocations, then retain 10% for CUDA/vLLM.
    required = weight_bytes * 1.25
    for tp in candidates:
        weakest_free = min(int(gpu["free"]) for gpu in gpus[:tp])
        if required / tp <= weakest_free * 0.90:
            return tp, gpu_count // tp
    available = sum(int(gpu["free"]) for gpu in gpus)
    # The 25% is a rough allowance. When the weights themselves fit on all
    # GPUs, run with all of them and let vLLM size the KV cache from what is
    # left (it fails clearly at start-up if that is not enough).
    if weight_bytes / candidates[-1] <= min(int(gpu["free"]) for gpu in gpus) * 0.90:
        print(
            f"Warning: {weight_bytes / GIB:.1f} GiB of weights leave little room for "
            f"the KV cache on {gpu_count} GPUs; using TP={candidates[-1]}",
            file=sys.stderr,
        )
        return candidates[-1], gpu_count // candidates[-1]
    raise RuntimeError(
        f"Model needs about {required / GIB:.1f} GiB including overhead, "
        f"but the usable GPUs expose {available / GIB:.1f} GiB free"
    )


def safe_model_name(model: str) -> str:
    name = "".join(character if character.isalnum() or character in "._-" else "_" for character in model)
    return name.strip("_")[-120:] or "model"


def run_and_log(
    command: list[str],
    env: dict[str, str],
    output_path: Path,
    model: str,
    started_at: float | None = None,
) -> int:
    log_dir = output_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{safe_model_name(model)}_{timestamp}.log"
    rendered_command = shlex.join(command)
    print(f"Log: {log_path}", flush=True)

    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(
            f"Model: {model}\n"
            f"Command: {rendered_command}\n\n"
        )
        log_file.flush()
        if started_at is None:
            started_at = time.monotonic()
        process = subprocess.Popen(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
        return_code = process.wait()
        elapsed_minutes = (time.monotonic() - started_at) / 60
        timing_line = f"\nTotal evaluation time: {elapsed_minutes:.2f} minutes\n"
        sys.stdout.write(timing_line)
        sys.stdout.flush()
        log_file.write(timing_line)
        log_file.flush()
        return return_code


def main() -> int:
    args = parse_args()
    tasks = selected_tasks(args.tasks)
    if args.num_concurrent <= 0:
        raise RuntimeError("--num-concurrent must be a positive integer")
    if args.hosted_on == "local":
        model_dir = Path(args.model_path).expanduser().resolve()
        if not model_dir.is_dir():
            raise RuntimeError(f"Local model path is not a directory: {model_dir}")
        model = str(model_dir)
    else:
        model = args.model_path

    # Keep every QIMMA generation deterministic, including future tasks whose
    # YAML configuration may omit an explicit temperature.
    generation_kwargs: dict[str, Any] = {"temperature": 0.0}
    if args.enable_thinking:
        if args.hosted_on == "openrouter":
            generation_kwargs["reasoning"] = {"enabled": True}
        else:
            # Task stop strings can occur inside reasoning. Let the model finish
            # at EOS or max_gen_toks so the complete trace is retained.
            generation_kwargs["until"] = []
    env = os.environ.copy()
    tp = dp = 1

    if args.hosted_on == "openrouter":
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise RuntimeError("OPENROUTER_API_KEY must be set for OpenRouter")
        backend = "local-chat-completions"
        model_args = ",".join(
            (
                f"model={model}",
                "base_url=https://openrouter.ai/api/v1/chat/completions",
                "tokenized_requests=False",
                f"num_concurrent={args.num_concurrent}",
                # A request that times out is still billed, and a retry pays
                # again: allow slow reasoning answers to finish.
                "timeout=900",
                "max_retries=8",
            )
        )
        env["OPENAI_API_KEY"] = env["OPENROUTER_API_KEY"]
    else:
        config = load_config(model, local_only=args.hosted_on == "local")
        weights = (
            local_weight_bytes(Path(model))
            if args.hosted_on == "local"
            else hf_weight_bytes(model, config)
        )
        gpus = available_gpus()
        tp, dp = infer_parallelism(gpus, weights, attention_heads(config))
        selected = [str(gpu["index"]) for gpu in gpus[: tp * dp]]
        env["CUDA_VISIBLE_DEVICES"] = ",".join(selected)
        backend = "vllm"
        max_model_len = supported_max_model_len(config)
        model_arg_parts = [
            f"pretrained={model}",
            "dtype=auto",
            f"tensor_parallel_size={tp}",
            f"data_parallel_size={dp}",
            "gpu_memory_utilization=0.90",
            "trust_remote_code=True",
        ]
        if max_model_len is not None:
            model_arg_parts.append(f"max_model_len={max_model_len}")
        else:
            print(
                "Warning: model context length is unknown; letting vLLM infer it",
                file=sys.stderr,
            )
        if args.enable_thinking:
            # lm-eval natively removes the reasoning trace before task filters
            # and metrics see the generated response.
            model_arg_parts.extend(
                (
                    "enable_thinking=True",
                    f"think_end_token={args.think_end_token}",
                )
            )
        model_args = ",".join(model_arg_parts)

    command = [
        sys.executable,
        "-m",
        "lm_eval",
        "run",
        "--model",
        backend,
        "--model_args",
        model_args,
        "--tasks",
        ",".join(tasks),
        "--batch_size",
        "1" if args.hosted_on == "openrouter" else (args.batch_size or "auto"),
        "--output_path",
        str(args.output_path.expanduser()),
        "--log_samples",
    ]

    if args.use_cache:
        command.extend(["--use_cache", args.use_cache])
    if args.limit:
        command.extend(["--limit", str(args.limit)])
    if args.use_chat_template:
        command.append("--apply_chat_template")
    if generation_kwargs:
        command.extend(
            ["--gen_kwargs", json.dumps(generation_kwargs, separators=(",", ":"))]
        )

    print(f"Tasks ({len(tasks)}): {','.join(tasks)}")
    print(f"Generation kwargs: {json.dumps(generation_kwargs, sort_keys=True)}")
    if args.hosted_on != "openrouter":
        print(f"Parallelism: TP={tp}, DP={dp}, GPUs={env['CUDA_VISIBLE_DEVICES']}")
    print("Command:", shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    return run_and_log(command, env, args.output_path.expanduser(), model)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
