#!/bin/bash
# Install the QIMMA v2 evaluation stack into the active Python environment.
#
#   bash install_req.sh          vLLM 0.30.0, torch 2.13.0, transformers 5.20.2
#                                (most leaderboard models)
#   bash install_req.sh --next   vLLM main at commit 9facbe4, transformers 5.27.1,
#                                for architectures vLLM 0.30.0 does not support
#                                yet (see "Software stacks" in README.md)
#
# Use a separate environment for each stack.
set -euo pipefail

STACK=default
case "${1:-}" in
    "") ;;
    --next) STACK=next ;;
    *) echo "Usage: bash install_req.sh [--next]"; exit 1 ;;
esac

pip install --upgrade pip uv

# vLLM first, so the frameworks below keep its torch and transformers.
if [[ "${STACK}" == next ]]; then
    VLLM_WHEEL="https://wheels.vllm.ai/9facbe4a4f29d3a49892845530d764990005abe7/vllm-0.35.0rc1.dev832%2Bg9facbe4a4-cp38-abi3-manylinux_2_28_x86_64.whl"
    TRANSFORMERS=5.27.1
    uv pip install "vllm @ ${VLLM_WHEEL}" "transformers==${TRANSFORMERS}" "numpy==2.3.2"
else
    TRANSFORMERS=5.20.2
    uv pip install "vllm==0.30.0" "transformers==${TRANSFORMERS}" "numpy==2.3.2"
fi
# Keep these versions while the frameworks install.
CONSTRAINTS="$(mktemp)"
uv pip freeze | grep -iE '^(vllm|torch|transformers|numpy)( @|==)' > "${CONSTRAINTS}"
export UV_CONSTRAINT="${CONSTRAINTS}"

# LM Evaluation Harness, QIMMA fork (the qimma_* tasks)
uv pip install -e "frameworks/qimma-lm-evaluation-harness[vllm]"

# EvalPlus, QIMMA fork (3LM HumanEval+ and MBPP+)
uv pip install -e frameworks/evalplus_qimma

# FannOrFlop (generation and the LLM judge)
uv pip install -r frameworks/FannOrFlop/requirements.txt

# Ray, for multi-node runs (run_evals.sh --nnodes N)
uv pip install "ray[default]==2.60.0"

python - <<'EOF'
import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
EOF
