#!/usr/bin/env bash
# active-learning chain (setting C): topology of al1 -> queries -> al2 -> topology -> al3 -> topology ; then reruns of failed ones
. ./env.sh; export MACE_THREADS=2
$PY run_queue.py 1 topo.py SC_ace3_al1
for k in 2 3; do
  p=$((k-1)); $PY -W ignore p6_active.py SC_ace3_al$p SC_ace3_al$k 192 > logs/active_al$k.log 2>&1 && $PY run_queue.py 1 topo.py SC_ace3_al$k
done
$PY run_queue.py 1 topo.py ace_2body_EF ace_2body_EFH ace_3body_EF_R
