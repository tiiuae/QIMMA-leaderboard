#!/usr/bin/env python3
"""Turn QIMMA result files into the leaderboard's per-benchmark scores and Average.

Usage: python qimma/aggregate.py <results dir> [...] [--json out.json]

Reads every results_*.json / results_*.jsonl under the given directories (the
--output-dir of run_evals.sh): lm-eval's results files, EvalPlus's
results_qimma-evalplus|0_*.json and FannOrFlop's results_qimma-fannorflop|0_*.jsonl.
Scores the files the way the leaderboard does:

* each benchmark is its primary metric (exact match, LLM judge score or pass@1),
  as a percentage;
* MedArabiQ is its four parts at 25% each: three exact-match parts and the
  judge-scored free-form part (fib_no_choices);
* when several files score the same benchmark, the newest one counts;
* Average is the plain mean of the 14 benchmarks.

A model with a missing benchmark gets no Average (the leaderboard's would be
over fewer benchmarks, so not comparable).
"""
import argparse
import glob
import json
import os
import sys
from datetime import datetime

EXACT_MATCH = "exact_match,answer"
LLM_JUDGE = "llm_judge_score,none"
MEDARABIQ = [
    ("qimma_medarabiq_fib_with_choices", EXACT_MATCH),
    ("qimma_medarabiq_mcq_bias", EXACT_MATCH),
    ("qimma_medarabiq_mcq_knowledge", EXACT_MATCH),
    ("qimma_medarabiq_fib_no_choices", LLM_JUDGE),
]

# (display name, source, task key, metric); the order is the leaderboard's.
BENCHMARKS = [
    ("AraDiCE-Culture", "lmeval", "qimma_aradice_culture", EXACT_MATCH),
    ("ArabicMMLU", "lmeval", "qimma_arabicmmlu", EXACT_MATCH),
    ("ArabCulture", "lmeval", "qimma_arabculture", EXACT_MATCH),
    ("PALMX", "lmeval", "qimma_palmx", EXACT_MATCH),
    ("Alyah", "lmeval", "qimma_alyah", EXACT_MATCH),
    ("AraTrust", "lmeval", "qimma_aratrust", EXACT_MATCH),
    ("MizanQA", "lmeval", "qimma_mizan", EXACT_MATCH),
    ("MedArabiQ", "lmeval", MEDARABIQ, None),
    ("ArabLegalQA", "lmeval", "qimma_arablegaleval", LLM_JUDGE),
    ("GAT", "lmeval", "qimma_gat", EXACT_MATCH),
    ("MedAraBench", "lmeval", "qimma_medarabench", EXACT_MATCH),
    ("HumanEval+", "code", "humaneval", "humaneval+"),
    ("MBPP+", "code", "mbpp", "mbpp+"),
    ("FannOrFlop", "fannorflop", "fannorflop", "overall_score"),
]


def parse_name(path):
    """(source, timestamp) from results_<name>_<%Y-%m-%dT%H-%M-%S.%f>.json[l], or None."""
    stem = os.path.basename(path).rsplit(".", 1)[0]
    if not stem.startswith("results"):
        return None
    head, _, stamp = stem.rpartition("_")
    try:
        when = datetime.strptime(stamp, "%Y-%m-%dT%H-%M-%S.%f")
    except ValueError:
        return None
    hint = head[len("results"):].lstrip("_").split("|", 1)[0].lower().replace("-", "").replace("_", "")
    if hint in {"qimmaevalplus", "qimmambpp", "evalplus", "humaneval", "mbpp"}:
        return "code", when
    if hint in {"qimmafannorflop", "fannorflop", "fannflop"}:
        return "fannorflop", when
    return "lmeval", when


def score(results, key, metric):
    """Benchmark score in [0, 1] from a file's "results", or None."""
    if isinstance(key, list):  # MedArabiQ: four parts, 25% each; all four required
        parts = [(results.get(task) or {}).get(m) for task, m in key]
        return None if any(p is None for p in parts) else sum(parts) / len(parts)
    value = (results.get(key) or {}).get(metric)
    return value if isinstance(value, (int, float)) else None


def collect(dirs):
    """{model: {benchmark: (timestamp, score)}}, keeping the newest file per benchmark."""
    scores = {}
    for d in dirs:
        for path in glob.glob(os.path.join(d, "**", "results_*.json*"), recursive=True):
            parsed = parse_name(path)
            if parsed is None:
                continue
            source, when = parsed
            try:
                with open(path) as f:
                    data = json.load(f)
            except (OSError, json.JSONDecodeError):
                print(f"skipped (not JSON): {path}", file=sys.stderr)
                continue
            results = data.get("results") or {}
            model = (data.get("model_name") or (data.get("config_general") or {}).get("model_name")
                     or ((data.get("config") or {}).get("model_args") or {}).get("pretrained") or "unknown")
            if isinstance(model, str) and model.startswith("pretrained="):  # lm-eval's model_args string
                model = model.split(",", 1)[0][len("pretrained="):]
            for name, src, key, metric in BENCHMARKS:
                if src != source:
                    continue
                value = score(results, key, metric)
                if value is None:
                    continue
                best = scores.setdefault(model, {}).get(name)
                if best is None or when > best[0]:
                    scores[model][name] = (when, value)
    return scores


def round2(x):
    """Round to 2 decimals as numpy/pandas do (rint(x * 100) / 100), which the
    leaderboard uses; Python's round(x, 2) differs on some ties."""
    return round(x * 100) / 100


def table(scores):
    rows = []
    for model, found in scores.items():
        row = {"Model Name": model}
        for name, *_ in BENCHMARKS:
            row[name] = round2(found[name][1] * 100) if name in found else None
        values = [row[name] for name, *_ in BENCHMARKS]
        # Mean of the rounded percentages, as the leaderboard computes it.
        row["Average"] = (round2(sum(values) / len(values))
                          if all(v is not None for v in values) else None)
        rows.append(row)
    return sorted(rows, key=lambda r: -(r["Average"] if r["Average"] is not None else -1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dirs", nargs="+", help="directories with results_* files")
    parser.add_argument("--json", help="also write the table to this JSON file")
    args = parser.parse_args()
    rows = table(collect(args.dirs))
    if not rows:
        sys.exit("No QIMMA results_* files found.")
    for row in rows:
        print(row["Model Name"])
        for name, *_ in BENCHMARKS:
            value = row[name]
            print(f"  {name:<16} {'missing' if value is None else f'{value:6.2f}'}")
        avg = row["Average"]
        print(f"  {'Average':<16} {'n/a (missing benchmarks)' if avg is None else f'{avg:6.2f}'}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
