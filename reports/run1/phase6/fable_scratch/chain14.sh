#!/usr/bin/env bash
# GPU chain 14 (after chain 13): small-subspace ablations
while ps -eo args | grep -qE "^bash scratch/fable/chain1[0123]"; do sleep 5; done
scripts/fable_run.sh "python scratch/fable/subspace2.py"
