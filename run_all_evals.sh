#!/bin/bash
set -euo pipefail
python eval_functs.py -c config/lighteval.yaml   | tee logs/lighteval.log
python eval_functs.py -c config/evalplus.yaml   | tee logs/evalplus.log