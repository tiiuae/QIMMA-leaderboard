#!/bin/bash
# Install the QIMMA v2 evaluation stack into the active Python environment.
# The leaderboard runs vLLM 0.30.0, torch 2.13.0 and transformers 5.20.2.
set -euo pipefail

pip install --upgrade pip uv

# vLLM first, so the frameworks below keep its torch and transformers.
uv pip install "vllm==0.30.0" "transformers==5.20.2"

# LM Evaluation Harness, QIMMA fork (the qimma_* tasks)
uv pip install -e "frameworks/qimma-lm-evaluation-harness[vllm]"

# EvalPlus, QIMMA fork (3LM HumanEval+ and MBPP+)
uv pip install -e frameworks/evalplus_qimma

# FannOrFlop (generation and the LLM judge)
uv pip install -r frameworks/FannOrFlop/requirements.txt

python - <<'EOF'
import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
EOF
