#!/bin/bash
set -euo pipefail
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model) export MODEL_NAME="$2"; shift ;;
        --type) export MODEL_TYPE="$2"; shift ;;
        --framework) export FRAMEWORK="$2"; shift ;;
        --tp) export TP="$2"; shift ;;
        --dtype) export PRECISION="$2"; shift ;;
    esac
    shift
done

# Validate required arguments
if [[ -z "${MODEL_NAME:-}" ]]; then
    echo "Error: --model is required! example --model Qwen/Qwen3-4B-Base"
    exit 1
fi
if [[ -z "${MODEL_TYPE:-}" ]]; then
    echo "Error: --type is required! example --type base"
    exit 1
fi
case "${FRAMEWORK:-}" in
    all|LightEval|EvalPlus|FannOrFlop)
        ;;
    *)
        echo "Error: --framework is missing or unknown value '${FRAMEWORK:-}'!"
        echo "Choose one of the following values:"
        echo "<flag>          <desc>"
        echo "all             runs all frameworks sequentially"
        echo "LightEval       runs the LightEval framework"
        echo "EvalPlus        runs the EvalPlus framework"
        echo "FannOrFlop      runs the FannOrFlop framework"
        exit 1
        ;;
esac

if [[ -z "${TP:-}" ]]; then
    echo "TP will be automatically detected from config.json file"
fi

if [[ -z "${PRECISION:-}" ]]; then
    echo "PRECISION default is auto"
fi

: "${MODEL_NAME:?MODEL_NAME required}"

echo "🔍 Fetching model config for: $MODEL_NAME"

read AUTO_TP MAX_MODEL_LEN AUTO_PRECISION <<< $(python - <<'EOF'
import os
import sys
from huggingface_hub import hf_hub_download
import json

model = os.environ["MODEL_NAME"]
gpus = int(os.popen("nvidia-smi -L | wc -l").read().strip())

# Download only config.json
config_path = hf_hub_download(repo_id=model, filename="config.json")
with open(config_path) as f:
    cfg = json.load(f)

def get_attr(cfg, *attrs):
    for attr in attrs:
        if attr in cfg:
            return cfg[attr]
        # Check nested configs
        for nested_name in ["text_config", "language_config", "llm_config", "language_model_config", "vision_config"]:
            nested = cfg.get(nested_name, {})
            if isinstance(nested, dict) and attr in nested:
                return nested[attr]
    return None

heads        = get_attr(cfg, "num_attention_heads")
vocab        = get_attr(cfg, "vocab_size")
vision_heads = get_attr(cfg, "num_heads")
max_pos      = get_attr(cfg, "max_position_embeddings")
dtype        = get_attr(cfg, "torch_dtype", "dtype")

# Cap max model len
max_model_len = min(max_pos, 8192) if max_pos is not None else 2048

# Precision
if dtype is None or dtype == "float32":
    precision = "bfloat16"
else:
    precision = "auto"

# Tensor parallelism
if heads is None:
    print(f"WARNING: could not find num_attention_heads for {model}", file=sys.stderr)
    tp = 1
else:
    valid = [
        tp for tp in range(1, gpus + 1)
        if heads % tp == 0
        and (vocab is None or vocab % tp == 0)
        and (vision_heads is None or vision_heads % tp == 0)
    ]
    tp = max(valid) if valid else 1

print(tp, max_model_len, precision)
EOF
)

TP=${TP:-$AUTO_TP}
PRECISION=${PRECISION:-$AUTO_PRECISION}

echo "---------------"
echo "CURRENT SET UP:"
echo "---------------"
echo "Model Name: $MODEL_NAME"
echo "Model Type: $MODEL_TYPE"
echo "Framework to run: $FRAMEWORK"
export TP
echo "TP: $TP"
export MAX_MODEL_LEN
echo "MAX_MODEL_LEN: $MAX_MODEL_LEN"
export PRECISION
echo "PRECISION: $PRECISION"

run_lighteval() {
    echo "--------------------"
    echo "LIGHTEVAL FRAMEWORK"
    echo "--------------------"
    python eval_functs.py -c configs/lighteval.yaml | tee logs/lighteval.log
}

run_evalplus() {
    echo "--------------------"
    echo "EVALPLUS FRAMEWORK"
    echo "--------------------"
    python eval_functs.py -c configs/evalplus.yaml | tee logs/evalplus.log
}

run_fannorflop() {
    echo "--------------------"
    echo "FANNORFLOP FRAMEWORK"
    echo "--------------------"
    export EVAL_SCRIPT="generate"
    python eval_functs.py -c configs/FannOrFlop.yaml | tee logs/FannOrFlop_generate.log
    export EVAL_SCRIPT="bertscore"
    python eval_functs.py -c configs/FannOrFlop.yaml | tee logs/FannOrFlop_bertScore.log
}

case $FRAMEWORK in
    all)
        run_lighteval
        run_evalplus
        run_fannorflop
        ;;
    LightEval)
        run_lighteval
        ;;
    EvalPlus)
        run_evalplus
        ;;
    FannOrFlop)
        run_fannorflop
        ;;
esac