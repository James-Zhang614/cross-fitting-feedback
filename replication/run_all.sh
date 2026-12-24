#!/bin/sh
# Reproduces every number of the paper from scratch.
set -e
export PYTHON=${PYTHON:-python3}
mkdir -p out results
$PYTHON code/tests.py
$PYTHON code/labels.py
$PYTHON code/check_identities.py
$PYTHON code/exp01_pilot.py
$PYTHON code/exp02_regime.py
$PYTHON code/exp03_grid.py
for s in main corr path recip grow growmore treemany small signs tails pilot high first more; do sh code/exp04_learners.sh $s; done
$PYTHON code/exp05_checks.py
sh code/exp06_real.sh data
$PYTHON code/shape.py
sh code/exp06_real.sh sims
$PYTHON code/exp07_pilot_channel.py
$PYTHON code/pilot_formula.py
$PYTHON code/pilot_cell.py
$PYTHON code/linear_smoother.py
$PYTHON code/summarize.py
$PYTHON code/independent.py xgb 30000 1 > results/second_implementation.txt
$PYTHON code/paper_tables.py
mkdir -p data; for f in growth ledger real; do $PYTHON code/tables.py ${f}fig > data/$f.csv; done; $PYTHON code/tables.py complexfig > data/complexity.csv
$PYTHON figures/make_figures.py
