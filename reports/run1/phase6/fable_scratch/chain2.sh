#!/usr/bin/env bash
# GPU chain 2 (starts after chain 1): rerun the crashed ablation, probe-direction candidates, patching localisation
while pgrep -f chain1.sh > /dev/null; do sleep 5; done
R() { scripts/fable_run.sh "python -m interp.analysis_cli $*"; }
R ablate --dir f_dm_opt4_L13
R patch --kind trajectory --layer 13 --pos opt4,opt9,opt10 --n 100
R patch --kind trajectory --layer 13 --pos opt0,opt1,opt2,opt3,opt5,opt6,opt7,opt8 --n 100
R patch --kind trajectory --layer 13 --pos decide --n 100
R patch --kind trajectory --layer 13 --pos focus --n 100
R patch --kind trajectory --layer 10 --pos focus --n 100
R ablate --dir f_pr_opt4_L13
R steer --dir f_pr_opt4_L13 --mode reflect
R steer --dir f_pr_focus_L10 --mode reflect
