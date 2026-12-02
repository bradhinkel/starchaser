#!/usr/bin/env bash
# GPU chain 8: fear dose-response on the negative side, centre check, aggression dose; then controls; then games
while ps -eo args | grep -qE "^bash scratch/fable/chain6"; do sleep 5; done
R() { scripts/fable_run.sh "python -m interp.analysis_cli $*"; }
R steer --dir f_dm_opt4_L13 --mode reflect --c 1.2
R steer --dir f_dm_opt4_L13 --mode scale --alpha -0.5
R steer --dir a_fire_L13 --mode scale --alpha 3
R ablate --dir a_fire_L13
R steer --dir ctl_pc20_0_L13 --mode reflect --c 3.2
R steer --dir ctl_pc20_1_L13 --mode reflect --c 2.2
R steer --dir ctl_pc20_2_L13 --mode reflect --c 2.1
R steer --dir ctl_pc20_3_L13 --mode reflect
R steer --dir f_dm_opt4_L13 --mode scale --alpha -2
R random-control --layer 13 --mode reflect --n 10
