#!/bin/bash
set -euo pipefail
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