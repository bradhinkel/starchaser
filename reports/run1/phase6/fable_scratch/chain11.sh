#!/usr/bin/env bash
# GPU chain 11 (after chain 10): subspace ablation at layer 13
while ps -eo args | grep -qE "^bash scratch/fable/chain10"; do sleep 5; done
scripts/fable_run.sh "python scratch/fable/subspace.py 13"
