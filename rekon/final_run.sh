#!/bin/bash
# after pipeline_rig.sh: simulation comparison incl. CNN, experiment evaluation, export for the web page
cd /nishome/kai/Documents/02_EIT/rekon
until [ -f logs/pipeline_rig.done ]; do sleep 60; done
OMP_NUM_THREADS=4 .venv/bin/python evaluate.py --workers 8 > logs/eval_final2.log 2>&1
.venv/bin/python export_viz.py --src results/compare --out results/compare/web --runs runs >> logs/eval_final2.log 2>&1
LOS=$(.venv/bin/python -c "import json;print(json.load(open('results/exp/tune_rig.json'))['best']['onestep'])")
LGN=$(.venv/bin/python -c "import json;print(json.load(open('results/exp/tune_rig.json'))['best']['gn'])")
OMP_NUM_THREADS=4 .venv/bin/python exp_eval.py --lam-os $LOS --lam-gn $LGN --workers 10 > logs/exp_eval.log 2>&1
.venv/bin/python export_exp.py --src results/exp --out results/compare/web >> logs/exp_eval.log 2>&1
echo done > logs/final_run.done
