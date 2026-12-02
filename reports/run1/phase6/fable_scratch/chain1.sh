#!/usr/bin/env bash
# GPU chain 1: ablate + reflect on states for the first fear candidates
for d in f_dm_opt4_L13 f_dm_focus_L11 f_dm_dec_L13 f_dm_opt4_L15; do
  scripts/fable_run.sh "python -m interp.analysis_cli ablate --dir $d"
  scripts/fable_run.sh "python -m interp.analysis_cli steer --dir $d --mode reflect"
done
