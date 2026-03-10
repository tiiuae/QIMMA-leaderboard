#!/bin/bash
#-----------------
##Set up lighteval
#-----------------
#PYTHON DEPENDENCIES: install LightEval in editable mode from its path, plus dependencies
# pip install -e frameworks/lighteval_qimma[multilingual,vllm]
# pip install -U vllm --extra-index-url https://wheels.vllm.ai/nightly
# pip install --upgrade pip &&  pip install "numpy<2" &&  pip install accelerate &&  pip install language_data

# export NLTK_DATA="${CONDA_PREFIX}/share/nltk_data"
# mkdir -p "${NLTK_DATA}"
# python -c "import nltk; nltk.download('punkt', quiet=True)"
# python -c "import vllm; print(f'vLLM version: {vllm.__version__}')"

#----------------------
##Set up evalplus_qimma
#----------------------
# pip install -e frameworks/evalplus_qimma

#------------------
##Set up FannorFlop
#------------------
apt-get update && apt-get install -y git-lfs
pip install -r frameworks/FannOrFlop/requirements.txt

pip install git+https://github.com/huggingface/transformers.git