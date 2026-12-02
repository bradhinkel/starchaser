#!/usr/bin/env bash
# GPU chain 7: controls. Variance-matched PC-subspace directions (reflect about own mean; one with the same +2.3 centre
# offset the fear direction has), then the official random-direction control.
while ps -eo args | grep -qE "^bash scratch/fable/chain6"; do sleep 5; done
R() { scripts/fable_run.sh "python -m interp.analysis_cli $*"; }
R steer --dir ctl_pc20_0_L13 --mode reflect
R steer --dir ctl_pc20_1_L13 --mode reflect
R steer --dir ctl_pc20_0_L13 --mode reflect --c 3.2
R steer --dir ctl_pc20_2_L13 --mode reflect --c 2.1
R random-control --layer 13 --mode reflect --n 10
