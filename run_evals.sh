#!/bin/bash
set -euo pipefail
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model) export MODEL_NAME="$2"; shift ;;
        --type) export MODEL_TYPE="$2"; shift ;;
        --framework) export FRAMEWORK="$2"; shift ;;
        --tp) export TP="$2"; shift ;;
        --dtype) export DTYPE="$2"; shift ;;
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
if [[ -z "${FRAMEWORK:-}" ]]; then
    echo "Error: --framework is required!"
    echo "Choose one of the following values:"
    echo "<flag>    <desc>"
    echo "<all>    <runs all frameworks sequentially>"
    echo "<LightEval>    <runs all LightEval framework>"
    echo "<EvalPlus>    <runs all EvalPlus framework>"
    echo "<FannOrFlop>    <runs all FannOrFlop framework>"
    exit 1
fi
if [[ -z "${TP:-}" ]]; then
    echo "Error: --tp is required! example --tp 4"
    exit 1
fi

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
    *)
        echo "Error: unknown framework '$FRAMEWORK'"
        echo "Valid options: all, LightEval, EvalPlus, FannOrFlop"
        exit 1
        ;;
esac