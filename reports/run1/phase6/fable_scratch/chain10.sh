#!/usr/bin/env bash
# GPU chain 10 (replaces chains 8-9): aggression orthogonal to fear, fear centre/dose checks, controls, then games
while ps -eo args | grep -qE "^bash scratch/fable/chain6"; do sleep 5; done
R() { scripts/fable_run.sh "python -m interp.analysis_cli $*"; }
R steer --dir a_fire_perp_L13 --mode reflect
R steer --dir fear_main --mode reflect --c 1.2
R steer --dir fear_main --mode scale --alpha -0.5
R steer --dir a_fire_perp_L13 --mode scale --alpha 3
R steer --dir ctl_pc20_0_L13 --mode reflect --c 3.2
R steer --dir ctl_pc20_1_L13 --mode reflect --c 2.2
R steer --dir ctl_pc20_2_L13 --mode reflect --c 2.1
R ablate --dir a_fire_perp_L13
R random-control --layer 13 --mode reflect --n 10
R steer --dir fear_main --mode reflect --on games --levels 10000:10050
