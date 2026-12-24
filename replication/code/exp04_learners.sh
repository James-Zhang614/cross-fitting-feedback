#!/bin/sh
# Experiment 4: learners. usage: sh code/exp04_learners.sh STAGE [replications for the robustness stages]
# Arguments of mlexp.py: design, error law, n, p, replications, learners, mode, options, tag, first replication.
PY=${PYTHON:-python3}; ALL=tree,rf,xgb,nn,sb,krr,lasso,enet; R=${2:-3000}; M="$PY -W ignore code/mlexp.py"
case "$1" in
main) $M multi chi2 400 5 6000 $ALL full;;
corr) $M multi chi2 400 5 1000 tree,rf,xgb,nn,sb,lasso,enet corr "{}" _corr; $M multi chi2 400 5 300 krr corr "{}" _corr;;
path) for l in 2 5 20 40; do $M multi chi2 400 5 3000 rf share "dict(leaf=$l)" _leaf$l; done
      for r in 15 120 240; do $M multi chi2 400 5 2000 xgb share "dict(rounds=$r)" _rounds$r; done;;
recip) for l in 2 10 40; do $M multi chi2 400 5 400 rf recip "dict(leaf=$l)" _recipleaf$l; done; for r in 15 60 240; do $M multi chi2 400 5 400 xgb recip "dict(rounds=$r)" _reciprounds$r; done
       $M multi chi2 400 5 400 tree,nn,sb recip "{}" _recip; $M pilot chi2 400 1 400 tree,rf,xgb recip "{}" _recip;;
grow) $M multi chi2 1600 5 1500 rf,xgb,nn,sb key;;
growmore) $M multi chi2 1600 5 4500 rf,xgb,nn,sb key "{}" _extra 1500;;
treemany) T="$M multi"; for i in 0 1; do $T chi2 400 5 100000 tree share "{}" _many_extra$i ${i}00000; done; for i in 2 3; do $T chi2 400 5 100000 tree full "{}" _many_extra$i ${i}00000; done
       $T chi2 1600 5 60000 tree key "{}" _many_extra0; $T chi2 1600 5 60000 tree full "{}" _many_extra1 60000; $T signs 400 5 100000 tree key "{}" _many_extra0; $T signs 400 5 100000 tree key "{}" _many_extra1 100000;;
small) for n in 100 200; do $M multi chi2 $n 5 4000 $ALL key; done;;
signs) $M multi signs 400 5 $R $ALL key;;
tails) for l in lognormal t4; do $M multi $l 400 5 $R $ALL key; done;;
pilot) $M pilot chi2 400 1 $R $ALL key;;
high) $M multi chi2 400 100 1000 $ALL key;;
first) $M multi chi2 400 5 3000 tree,rf,xgb,nn key "dict(insample=1)" _insample;;
more) $M multi chi2 400 5 14000 rf,xgb,nn,sb key "{}" _extra 6000;;
esac
