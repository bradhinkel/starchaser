#!/usr/bin/env bash
# GPU chain 12 (after chain 11): aggression dose-response at larger magnitudes
while ps -eo args | grep -qE "^bash scratch/fable/chain1[01]"; do sleep 5; done
R() { scripts/fable_run.sh "python -m interp.analysis_cli $*"; }
R steer --dir aggr_main --mode scale --alpha 8
R steer --dir aggr_main --mode scale --alpha -4
R steer --dir a_fire_L13 --mode scale --alpha 3
