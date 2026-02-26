#!/bin/bash
pip install --upgrade pip
##Set up lighteval
# install LightEval in editable mode from its path, plus dependencies
pip install -e frameworks/lighteval_qimma[multilingual,vllm] \
    "numpy<2" accelerate transformers==4.57.6 language_data
    
##Set up evalplus_qimma
pip install -e frameworks/evalplus_qimma
