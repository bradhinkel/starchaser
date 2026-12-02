#!/usr/bin/env bash
# GPU chain 6: aggression candidates, fear dose-response by scaling, later-layer option-danger, aggression patching
while ps -eo args | grep -qE "^bash scratch/fable/chain4"; do sleep 5; done
R() { scripts/fable_run.sh "python -m interp.analysis_cli $*"; }
OPTS=opt0,opt1,opt2,opt3,opt4,opt5,opt6,opt7,opt8,opt9,opt10
R steer --dir a_dm_opt9_L13 --mode reflect
R steer --dir a_fire_L13 --mode reflect
R steer --dir f_dm_opt4_L13 --mode scale --alpha 3
R steer --dir a_dm_opt9_L13 --mode scale --alpha 4
R ablate --dir od_L16
R steer --dir od_L16 --mode reflect
R steer --dir a_al_opt4_L12 --mode reflect
R steer --dir a_eng_opt4_L12 --mode reflect
R patch --kind aggression --layer 13 --pos $OPTS,decide --n 60
R patch --kind aggression --layer 16 --pos $OPTS,decide --n 60
R patch --kind aggression --layer 20 --pos opt9,opt10 --n 60
R steer --dir f_dm_opt4_L13 --mode scale --alpha 2
