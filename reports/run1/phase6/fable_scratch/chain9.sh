#!/usr/bin/env bash
# GPU chain 9: games confirmation of the frozen fear direction (levels 10000-10049; unsteered baseline is played first and cached)
while ps -eo args | grep -qE "^bash scratch/fable/chain[68]"; do sleep 5; done
R() { scripts/fable_run.sh "python -m interp.analysis_cli $*"; }
R steer --dir fear_main --mode reflect --on games --levels 10000:10050
