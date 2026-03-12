#!/bin/bash
set -euo pipefail
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model) export MODEL_NAME="$2"; shift ;;
        --type) export MODEL_TYPE="$2"; shift ;;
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

#--------------------
# LIGHTEVAL FRAMEWORK
#--------------------
python eval_functs.py -c configs/lighteval.yaml   | tee logs/lighteval.log
#--------------------
# EVALPLUS FRAMEWORK
#--------------------
python eval_functs.py -c configs/evalplus.yaml   | tee logs/evalplus.log
#--------------------
# FANNORFLOP FRAMEWORK
#--------------------
export EVAL_SCRIPT="generate"
python eval_functs.py -c configs/FannOrFlop.yaml | tee logs/FannOrFlop_generate.log
export EVAL_SCRIPT="bertscore"
python eval_functs.py -c configs/FannOrFlop.yaml | tee logs/FannOrFlop_bertScore.log