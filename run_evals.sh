#!/bin/bash
# Evaluate an instruct (chat) model on the QIMMA v2 benchmarks.
#
#   bash run_evals.sh --model Qwen/Qwen3-8B [--framework all|lmeval|evalplus|fannorflop]
#                     [--output-dir results] [--tp N] [--dtype auto|bfloat16|...]
#                     [--think-end-token TOKEN] [--lmeval-cache]
#
# Multi-node (models that do not fit on one node), run on every node:
#   bash run_evals.sh --model M --nnodes N --node-rank R --head-addr HEAD_IP [--net-if IFACE] ...
# Rank 0 is the head: it runs the suites. Other ranks join its Ray cluster and
# exit when the head stops it. TP = GPUs per node, PP = nodes.
#
# Runs the same commands as the leaderboard jobs:
#   lmeval      LM Evaluation Harness (QIMMA fork): MCQ, ArabLegalQA, MizanQA, ...
#   evalplus    EvalPlus: 3LM HumanEval+ and MBPP+ (Arabic), pass@1
#   fannorflop  FannOrFlop: poem explanation, scored by an LLM judge
#
# Reasoning is left at the model's default. The end-of-thinking delimiter is
# read from the chat template (qimma/detect_thinking.py); --think-end-token
# overrides it. Then: python qimma/aggregate.py <output dir> for the scores.
set -euo pipefail

FRAMEWORK=all
OUTPUT_DIR=results
THINK_OVERRIDE=""
NNODES=1
NODE_RANK=0
HEAD_ADDR=""
RAY_PORT=6379
NET_IF=""
LMEVAL_CACHE=0
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model) MODEL_NAME="$2"; shift ;;
        --framework) FRAMEWORK="$2"; shift ;;
        --output-dir) OUTPUT_DIR="$2"; shift ;;
        --tp) TP_OVERRIDE="$2"; shift ;;
        --dtype) DTYPE_OVERRIDE="$2"; shift ;;
        --think-end-token) THINK_OVERRIDE="$2"; shift ;;
        --lmeval-cache) LMEVAL_CACHE=1 ;;
        --nnodes) NNODES="$2"; shift ;;
        --node-rank) NODE_RANK="$2"; shift ;;
        --head-addr) HEAD_ADDR="$2"; shift ;;
        --ray-port) RAY_PORT="$2"; shift ;;
        --net-if) NET_IF="$2"; shift ;;
        -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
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
if [[ "${NNODES}" -gt 1 && -z "${HEAD_ADDR}" ]]; then
    echo "Error: --head-addr (the rank-0 node's address) is required with --nnodes > 1"
    exit 1
fi

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_NAME
GPUS="$(nvidia-smi -L | wc -l)"
export GPUS_PER_NODE="${GPUS}"

# vLLM settings used on the leaderboard. torch.compile is off for EvalPlus and
# FannOrFlop; lm-eval runs with vLLM's defaults (see run_lmeval).
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_FLASH_ATTN_VERSION="${VLLM_FLASH_ATTN_VERSION:-2}"
export VLLM_TORCH_COMPILE_LEVEL="${VLLM_TORCH_COMPILE_LEVEL:-0}"
export VLLM_USE_DEEP_GEMM="${VLLM_USE_DEEP_GEMM:-0}"
export VLLM_MOE_USE_DEEP_GEMM="${VLLM_MOE_USE_DEEP_GEMM:-0}"
# Recent vLLM (install_req.sh --next) accepts at most 4 stop strings per request
# by default; EvalPlus sends 7. Older vLLM ignores this variable.
export VLLM_MAX_STOP_STRINGS="${VLLM_MAX_STOP_STRINGS:-64}"
# Runtime fixes for vLLM and lm-eval (retry of empty answers after thinking,
# engine arguments, multi-node, freeing GPU memory before the judge loads, ...).
export PYTHONPATH="${REPO_DIR}/qimma/site${PYTHONPATH:+:${PYTHONPATH}}"

echo "🔽 Downloading ${MODEL_NAME}"
hf download "${MODEL_NAME}" >/dev/null

# -------------------------------------------------------------------
# Multi-node: one Ray cluster over the nodes. Rank 0 runs the suites; each
# suite's vLLM engine spans the cluster (TP inside a node, PP across nodes,
# see _apply_multinode in qimma/site/sitecustomize.py). Pipeline parallelism
# sends small activations between nodes, so Ethernet is enough: InfiniBand is
# off unless NCCL_IB_DISABLE=0 is set.
# -------------------------------------------------------------------
if [[ "${NNODES}" -gt 1 ]]; then
    export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
    if [[ -n "${NET_IF}" ]]; then
        export NCCL_SOCKET_IFNAME="${NET_IF}" GLOO_SOCKET_IFNAME="${NET_IF}"
    fi
    # Ray starts the vLLM workers with the environment of `ray start`.
    RAY_ENV=(env -u TORCHDYNAMO_DISABLE -u TORCH_COMPILE -u VLLM_DISABLE_COMPILE)
    echo "🌐 Multi-node: rank ${NODE_RANK}/${NNODES}, head ${HEAD_ADDR}:${RAY_PORT}"
    if [[ "${NODE_RANK}" -gt 0 ]]; then
        for _ in $(seq 1 120); do
            python -c "import socket,sys; s=socket.socket(); s.settimeout(3); sys.exit(s.connect_ex(('${HEAD_ADDR}', ${RAY_PORT})))" && break
            sleep 10
        done
        # --block: returns when the head stops the cluster at the end of its run.
        exec "${RAY_ENV[@]}" ray start --address="${HEAD_ADDR}:${RAY_PORT}" --num-gpus="${GPUS}" --disable-usage-stats --block
    fi
    trap 'ray stop --force >/dev/null 2>&1 || true' EXIT
    "${RAY_ENV[@]}" ray start --head --port="${RAY_PORT}" --num-gpus="${GPUS}" --disable-usage-stats
    WANT=$(( NNODES * GPUS ))
    for _ in $(seq 1 180); do
        HAVE=$(python -c "import ray; ray.init(address='auto', logging_level='ERROR'); print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null | tail -1)
        echo "Ray cluster GPUs: ${HAVE:-0}/${WANT}"
        [[ "${HAVE:-0}" -ge "${WANT}" ]] && break
        sleep 10
    done
    [[ "${HAVE:-0}" -ge "${WANT}" ]] || { echo "❌ Ray cluster never reached ${WANT} GPUs"; exit 1; }
    export RAY_ADDRESS=auto QIMMA_PP_SIZE="${NNODES}"
    # Multi-node runs take days: save lm-eval answers as they come.
    LMEVAL_CACHE=1
fi

mkdir -p "${OUTPUT_DIR}/logs"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd)"
LOG_DIR="${OUTPUT_DIR}/logs"

python - <<'EOF'
import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
EOF

read -r AUTO_TP MAX_MODEL_LEN AUTO_DTYPE <<< "$(python "${REPO_DIR}/qimma/resolve_model.py")"
TP="${TP_OVERRIDE:-${AUTO_TP}}"
[[ "${NNODES}" -gt 1 ]] && TP="${GPUS}"  # one full node per pipeline stage
PRECISION="${DTYPE_OVERRIDE:-${AUTO_DTYPE}}"
THINK_END="${THINK_OVERRIDE:-$(python "${REPO_DIR}/qimma/detect_thinking.py")}"

echo "----------------"
echo "Model:      ${MODEL_NAME}"
echo "Frameworks: ${FRAMEWORK}"
echo "Nodes:      ${NNODES} x ${GPUS} GPUs (EvalPlus and FannOrFlop use TP=${TP})"
echo "dtype:      ${PRECISION}"
echo "Thinking:   ${THINK_END:-off}"
echo "Output:     ${OUTPUT_DIR}"
echo "----------------"

run_lmeval() {
    echo "▶️ LM Evaluation Harness"
    local extra launcher="${REPO_DIR}/qimma/run_qimma_lmeval.py"
    if [[ -n "${THINK_END}" ]]; then
        extra=(--enable-thinking --think-end-token "${THINK_END}")
    else
        extra=(--no-enable-thinking)
    fi
    if [[ "${LMEVAL_CACHE}" == 1 ]]; then
        # Saves answers every QIMMA_LMEVAL_CHUNK requests; a rerun skips them.
        # Lower the chunk for models whose KV / Mamba cache holds fewer
        # sequences (vLLM says so at start-up), e.g. 256 for Qwen3.8-27B.
        extra+=(--use-cache "${OUTPUT_DIR}/lmeval_cache" --batch-size "${QIMMA_LMEVAL_CHUNK:-1024}")
    fi
    # Single node: the launcher picks TP and DP itself.
    [[ "${NNODES}" -gt 1 ]] && launcher="${REPO_DIR}/qimma/run_qimma_lmeval_multinode.py"
    env -u TORCHDYNAMO_DISABLE -u TORCH_COMPILE -u VLLM_DISABLE_COMPILE \
        python "${launcher}" \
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
    local extra=(--apply_chat_template --max_model_len 32768)
    if [[ "${NNODES}" -gt 1 ]]; then
        extra+=(--dp 1)
    else
        extra+=(--dp "$(( GPUS / TP ))")
    fi
    [[ -n "${THINK_END}" ]] && extra+=(--enable_thinking --thinking_end_token "${THINK_END}")
    (
        cd "${REPO_DIR}/frameworks/FannOrFlop/evaluation"
        python generate.py --model "${MODEL_NAME}" --provider vllm --trust_remote_code \
            "${extra[@]}" 2>&1 | tee "${LOG_DIR}/FannOrFlop_generate.log"
        # Judge: Qwen/Qwen3.5-27B by default (--judge_model to change it), on
        # this node only.
        env -u QIMMA_PP_SIZE -u RAY_ADDRESS \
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
echo "✅ Done: results in ${OUTPUT_DIR}. Scores: python ${REPO_DIR}/qimma/aggregate.py ${OUTPUT_DIR}"
