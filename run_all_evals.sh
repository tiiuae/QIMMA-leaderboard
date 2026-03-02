#!/bin/bash
set -euo pipefail
python eval_functs.py -c configs/lighteval.yaml   | tee logs/lighteval.log
python eval_functs.py -c configs/evalplus.yaml   | tee logs/evalplus.log

export EVAL_SCRIPT="generate"
python eval_functs.py -c configs/FannOrFlop.yaml | tee logs/FannOrFlop_generate.log
export EVAL_SCRIPT="bertscore"
python eval_functs.py -c configs/FannOrFlop.yaml | tee logs/FannOrFlop_bertScore.log