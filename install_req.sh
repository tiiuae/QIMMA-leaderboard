#!/bin/bash
#-----------------
##Set up lighteval
#-----------------
# PYTHON DEPENDENCIES: install LightEval in editable mode from its path, plus dependencies
pip install -e frameworks/lighteval_qimma[multilingual,vllm]
pip install -U vllm --extra-index-url https://wheels.vllm.ai/nightly
pip install language_data
#----------------------
##Set up evalplus_qimma
#----------------------
pip install -e frameworks/evalplus_qimma

#------------------
##Set up FannorFlop
#------------------
pip install -r frameworks/FannOrFlop/requirements.txt

pip install git+https://github.com/huggingface/transformers.git