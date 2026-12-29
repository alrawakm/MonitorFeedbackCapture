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
python sonnet_rule_analysis.py > sonnet_rule_results.txt
python sonnet_refusal_sensitivity.py > sonnet_refusal_sensitivity.txt
cd ../firewall
python analyse_fw.py 2 > final_results.txt
python fitted_fw.py > fitted_results.txt
cd ../experiment
python two_task_summary.py > two_task_summary.txt
