#!/bin/bash
##Set up lighteval
# install LightEval in editable mode from its path, plus dependencies
pip install -e frameworks/lighteval_qimma[multilingual,vllm]
pip install --upgrade pip
pip install "numpy<2" accelerate transformers==4.57.6 language_data 

##Set up evalplus_qimma
pip install -e frameworks/evalplus_qimma

##Set up FannorFlop
pip install -r frameworks/FannOrFlop/requirements.txt
