#!/usr/bin/env bash
# GPU chain 5: option-danger direction at L13 and L16
while pgrep -f "chain4.sh" > /dev/null; do sleep 5; done
R() { scripts/fable_run.sh "python -m interp.analysis_cli $*"; }
R ablate --dir od_L16
R steer --dir od_L16 --mode reflect
R steer --dir od_L13 --mode reflect
R ablate --dir od_L13
