#!/usr/bin/env bash
# GPU chain 4: hold axis vs threat-specific component, patch layer sweep at option tokens, additive dose-response
while pgrep -f "interp.analysis_cli (steer|ablate|patch|random)" > /dev/null; do sleep 5; done
R() { scripts/fable_run.sh "python -m interp.analysis_cli $*"; }
OPTS=opt0,opt1,opt2,opt3,opt4,opt5,opt6,opt7,opt8,opt9,opt10
R steer --dir hold_opt4_L13 --mode reflect
for L in 13 16 20 22; do R patch --kind trajectory --layer $L --pos $OPTS,decide --n 60; done
R patch --kind trajectory --layer 20 --pos $OPTS --n 60
R patch --kind trajectory --layer 20 --pos decide --n 60
R steer --dir f_dm_opt4_L13 --mode add --alpha -2.8
R steer --dir f_dm_opt4_L13 --mode add --alpha 2.8
R steer --dir f_pool_opts_L13 --mode reflect
