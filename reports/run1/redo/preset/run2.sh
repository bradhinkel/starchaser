#!/bin/bash
# Amendment 5: T1b, then the preset search (check -> search -> select -> confirm). Stops at the first failure.
cd /home/bradhinkel/Starchaser
export SC_CONFIG=configs/dagger5-kev0.8b.yaml SC_P5=runs/phase5r5 SC_P6=runs/phase6r5 PYTHONPATH=.
PY=envs/.venv-model/bin/python
O=runs/preset_r5
step() { n=$1; log=$2; shift 2; echo "== $n $(date -Is)" >> $O/steps.log; "$@" >> $O/$log 2>&1; rc=$?; echo "rc=$rc $(date -Is)" >> $O/steps.log; [ $rc -eq 0 ] || { echo "$n rc=$rc" > $O/failed; exit $rc; }; }
step search   search.log  $PY -m interp.preset search
step select   select.log  $PY -m interp.preset select
step confirm  confirm.log $PY -m interp.preset confirm
date -Is > $O/all.done
