#!/bin/sh
# Experiment 6: real regressions (20 random divisions into folds; needs the package wooldridge) and simulations that keep their covariates, fitted variances and residual distribution
PY=${PYTHON:-python3}; R=${2:-2000}
case "$1" in
data) $PY -W ignore code/realdata.py 20;;
sims) for x in "smoking 807 6" "wage1976 526 6" "earnings 616 6" "women1975 428 5"; do set -- $x; $PY -W ignore code/mlexp.py real:$1 boot $2 $3 $R rf,xgb,nn,sb key; done;;
esac
