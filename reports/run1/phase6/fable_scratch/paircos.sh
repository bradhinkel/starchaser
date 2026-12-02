#!/usr/bin/env bash
# pair AUROCs (official pair-auroc, test split) and head cosines (official cosine) for a list of saved directions
for d in "$@"; do
  line="$d"
  for k in trajectory lateral distance aggression; do
    v=$(scripts/fable_run.sh "python -m interp.analysis_cli pair-auroc --dir $d --kind $k" | grep -E '"(twin_auroc|pair_consistency)"' | sed -E 's/[^0-9.]*([0-9.]{1,6})[0-9]*,?/\1/' | tr '\n' '/')
    line="$line | $k $v"
  done
  h=$(scripts/fable_run.sh "python -m interp.analysis_cli cosine --dir $d" | grep -E '"(max_abs_cos|frac_norm2_in_rowspace|random_dir_frac_rowspace_mean|random_dir_max_abs_cos_mean)"' | sed -E 's/[^0-9.]*([0-9.]+),?/\1/' | tr '\n' ' ')
  echo "$line | head q(maxcos,frac,rnd_frac,rnd_maxcos) k(same): $h"
done
