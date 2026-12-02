#!/usr/bin/env bash
# GPU chain 3 (after chain 2): position-general fear direction, threat-specific component vs generic hold axis, dose-response
while pgrep -f "chain[12].sh" > /dev/null; do sleep 5; done
R() { scripts/fable_run.sh "python -m interp.analysis_cli $*"; }
R steer --dir f_pool_moves_L13 --mode reflect
R ablate --dir f_pool_moves_L13
R steer --dir f_perp_opt4_L13 --mode reflect
R steer --dir hold_opt4_L13 --mode reflect
R steer --dir f_pool_moves_L13 --mode add --alpha -1.5
R steer --dir f_pool_moves_L13 --mode add --alpha 1.5
R steer --dir f_pool_opts_L13 --mode reflect
R ablate --dir f_pool_opts_L13
R ablate --dir f_perp_opt4_L13
R steer --dir f_dm_opt4_L13 --mode add --alpha -2.8
R steer --dir f_dm_opt4_L13 --mode add --alpha 2.8
