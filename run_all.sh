#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python simulation/reproduction/run.py
cd experiment
if [ "${COLLECT:-0}" = 1 ]; then python collect.py >kernel.txt; fi
python train.py > train.log
python retrieval.py
python analyze.py > report.txt
python robustness.py > extra.log
python validate.py > validation.txt
cat validation.txt
python local_llm.py
