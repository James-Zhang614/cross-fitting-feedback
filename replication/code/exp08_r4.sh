#!/bin/sh
# Fourth-round experiments; run from the replication directory. About four hours on four cores in all.
# usage: sh code/exp08_r4.sh table3|compare|decomp|summary
PY=${PYTHON:-python3}
case "$1" in
table3) $PY code/one_residual.py;;                                   # Table 3 (seconds)
compare) $PY -W ignore code/mlexp2.py compare 400 20000 tree,treef,lasso,lassof     # Table 15
         $PY -W ignore code/mlexp2.py compare 400 6000 krr,krrf
         $PY -W ignore code/mlexp2.py compare 1600 6000 tree,treef,lasso,lassof;;
decomp)  L=tree,rf,xgb,nn,sb,krr,lasso,enet                          # Tables 17 and 18: the 6,000 draws of Table 4, then 14,000 more
         $PY -W ignore code/mlexp.py multi chi2 400 5 6000 $L decomp '{}' _decomp
         $PY -W ignore code/mlexp.py multi chi2 400 5 14000 $L decomp '{}' _decomp_extra 6000;;
summary) $PY -W ignore code/summarize2.py compare decomp             # results/compare*.csv, results/decomposition*.csv
         $PY code/paper_numbers.py > results/paper_numbers.txt;;     # every number the fourth-round text and tables quote
esac
