#!/bin/bash
# Path to your conda initialization script
source /home/ken/anaconda3/etc/profile.d/conda.sh
# Activate the desired conda environment
conda activate xpu-test
cd /home/ken/git/finbert-test
python3 news_analyzer.py
cp output/*.json ../orch/models_output_json/finbert-test/
