#!/bin/bash
# Evaluate an instruct (chat) model on the QIMMA v2 benchmarks.
#
#   bash run_evals.sh --model Qwen/Qwen3-8B [--framework all|lmeval|evalplus|fannorflop]
#                     [--output-dir results] [--tp N] [--dtype auto|bfloat16|...]
#                     [--think-end-token TOKEN]
#
# Runs the same commands as the leaderboard jobs, on one node with all its GPUs:
#   lmeval      LM Evaluation Harness (QIMMA fork): MCQ, ArabLegalQA, MizanQA, ...
#   evalplus    EvalPlus: 3LM HumanEval+ and MBPP+ (Arabic), pass@1
#   fannorflop  FannOrFlop: poem explanation, scored by an LLM judge
#
# Reasoning is left at the model's default. The end-of-thinking delimiter is
# read from the chat template (qimma/detect_thinking.py); --think-end-token
# overrides it.
set -euo pipefail

FRAMEWORK=all
OUTPUT_DIR=results
THINK_OVERRIDE=""
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model) MODEL_NAME="$2"; shift ;;
        --framework) FRAMEWORK="$2"; shift ;;
        --output-dir) OUTPUT_DIR="$2"; shift ;;
        --tp) TP_OVERRIDE="$2"; shift ;;
        --dtype) DTYPE_OVERRIDE="$2"; shift ;;
        --think-end-token) THINK_OVERRIDE="$2"; shift ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "Error: unknown argument '$1'"; exit 1 ;;
    esac
    shift
done

if [[ -z "${MODEL_NAME:-}" ]]; then
    echo "Error: --model is required, for example --model Qwen/Qwen3-8B"
    exit 1
fi
case "${FRAMEWORK}" in
    all|lmeval|evalplus|fannorflop) ;;
    *)
        echo "Error: unknown --framework '${FRAMEWORK}'. Choose one of:"
        echo "  all         all three frameworks, in sequence (default)"
        echo "  lmeval      LM Evaluation Harness"
        echo "  evalplus    EvalPlus"
        echo "  fannorflop  FannOrFlop"
        exit 1
        ;;
esac

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_NAME
mkdir -p "${OUTPUT_DIR}/logs"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd)"
LOG_DIR="${OUTPUT_DIR}/logs"

# vLLM settings used on the leaderboard. torch.compile is off for EvalPlus and
# FannOrFlop; lm-eval runs with vLLM's defaults (see run_lmeval).
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_FLASH_ATTN_VERSION="${VLLM_FLASH_ATTN_VERSION:-2}"
export VLLM_TORCH_COMPILE_LEVEL="${VLLM_TORCH_COMPILE_LEVEL:-0}"
export VLLM_USE_DEEP_GEMM="${VLLM_USE_DEEP_GEMM:-0}"
export VLLM_MOE_USE_DEEP_GEMM="${VLLM_MOE_USE_DEEP_GEMM:-0}"
# Runtime fixes for vLLM and lm-eval (retry of empty answers after thinking,
# engine arguments, freeing GPU memory before the judge loads, ...).
export PYTHONPATH="${REPO_DIR}/qimma/site${PYTHONPATH:+:${PYTHONPATH}}"

echo "🔽 Downloading ${MODEL_NAME}"
hf download "${MODEL_NAME}" >/dev/null

python - <<'EOF'
import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
EOF

read -r AUTO_TP MAX_MODEL_LEN AUTO_DTYPE <<< "$(python "${REPO_DIR}/qimma/resolve_model.py")"
TP="${TP_OVERRIDE:-${AUTO_TP}}"
PRECISION="${DTYPE_OVERRIDE:-${AUTO_DTYPE}}"
GPUS="$(nvidia-smi -L | wc -l)"
THINK_END="${THINK_OVERRIDE:-$(python "${REPO_DIR}/qimma/detect_thinking.py")}"

echo "----------------"
echo "Model:      ${MODEL_NAME}"
echo "Frameworks: ${FRAMEWORK}"
echo "GPUs:       ${GPUS} (EvalPlus and FannOrFlop use TP=${TP})"
echo "dtype:      ${PRECISION}"
echo "Thinking:   ${THINK_END:-off}"
echo "Output:     ${OUTPUT_DIR}"
echo "----------------"

run_lmeval() {
    echo "▶️ LM Evaluation Harness"
    local extra
    if [[ -n "${THINK_END}" ]]; then
        extra=(--enable-thinking --think-end-token "${THINK_END}")
    else
        extra=(--no-enable-thinking)
    fi
    # The launcher picks TP and DP itself.
    env -u TORCHDYNAMO_DISABLE -u TORCH_COMPILE -u VLLM_DISABLE_COMPILE \
        python "${REPO_DIR}/qimma/run_qimma_lmeval.py" \
        --output-path "${OUTPUT_DIR}/lmeval" \
        --model-path "${MODEL_NAME}" \
        "${extra[@]}" 2>&1 | tee "${LOG_DIR}/lmeval.log"
    # MedArabiQ mixes exact-match and judge-scored subtasks: add its group score.
    python "${REPO_DIR}/qimma/group_scores.py" "${OUTPUT_DIR}/lmeval"
}

run_evalplus() {
    echo "▶️ EvalPlus"
    evalplus.evaluate --model "${MODEL_NAME}" \
        --dataset mbbplus \
        --backend vllm \
        --tp "${TP}" \
        --greedy \
        --trust_remote_code True \
        --dtype "${PRECISION}" \
        --output-dir "${OUTPUT_DIR}/evalplus" 2>&1 | tee "${LOG_DIR}/evalplus.log"
}

run_fannorflop() {
    echo "▶️ FannOrFlop"
    # 32k context: reasoning models need the room before they answer.
    local extra=(--apply_chat_template --max_model_len 32768 --dp "$(( GPUS / TP ))")
    [[ -n "${THINK_END}" ]] && extra+=(--enable_thinking --thinking_end_token "${THINK_END}")
    (
        cd "${REPO_DIR}/frameworks/FannOrFlop/evaluation"
        python generate.py --model "${MODEL_NAME}" --provider vllm --trust_remote_code \
            "${extra[@]}" 2>&1 | tee "${LOG_DIR}/FannOrFlop_generate.log"
        # Judge: Qwen/Qwen3.5-27B by default (--judge_model to change it).
        python open_judge.py --model "${MODEL_NAME}" --out_dir "${OUTPUT_DIR}/fannorflop" \
            2>&1 | tee "${LOG_DIR}/FannOrFlop_judge.log"
    )
}

case "${FRAMEWORK}" in
    all) run_lmeval; run_evalplus; run_fannorflop ;;
    lmeval) run_lmeval ;;
    evalplus) run_evalplus ;;
    fannorflop) run_fannorflop ;;
esac
echo "✅ Done: results in ${OUTPUT_DIR}"
