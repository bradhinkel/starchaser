#!/usr/bin/env bash
# GPU chain 13 (after chain 12): games controls - ablation of fear_main, and a variance-matched control direction reflected
while ps -eo args | grep -qE "^bash scratch/fable/chain1[012]"; do sleep 5; done
R() { scripts/fable_run.sh "python -m interp.analysis_cli $*"; }
R ablate --dir fear_main --on games --levels 10000:10050
R steer --dir ctl_pc20_1_L13 --mode reflect --c 2.2 --on games --levels 10000:10050
