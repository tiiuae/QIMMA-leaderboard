#!/bin/bash

pip install --upgrade pip  uv
uv pip install "numpy<2" &&  uv pip install language_data

#-----------------
##Set up lighteval
#-----------------

uv pip install -e frameworks/lighteval_qimma[multilingual,vllm]

#----------------------
##Set up evalplus_qimma
#----------------------
uv pip install -e frameworks/evalplus_qimma

#------------------
##Set up FannorFlop
#------------------
uv pip install -r frameworks/FannOrFlop/requirements.txt

export NLTK_DATA="${CONDA_PREFIX}/share/nltk_data"
mkdir -p "${NLTK_DATA}"
python -c "import nltk; nltk.download('punkt', quiet=True)"

uv pip install vllm transformers --upgrade --ignore-installed