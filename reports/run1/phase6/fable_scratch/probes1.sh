#!/usr/bin/env bash
# saved probe candidates (official probe command, with carry), run 6 at a time
run() { scripts/fable_run.sh "OMP_NUM_THREADS=2 python -m interp.analysis_cli probe --label $1 --layer $2 --pos $3 --save $4" > /dev/null; }
run bolt_threat_8 10 focus f_pr_focus_L10 &
run bolt_threat_8 13 opt4 f_pr_opt4_L13 &
run bolt_threat_8 13 decide f_pr_dec_L13 &
run bolt_threat_8 13 opt9 f_pr_opt9_L13 &
run enemy_engageable_8 12 opt4 a_eng_opt4_L12 &
run enemy_engageable_8 12 opt9 a_eng_opt9_L12 &
wait
run enemy_engageable_8 12 decide a_eng_dec_L12 &
run enemy_aligned 12 opt4 a_al_opt4_L12 &
run enemy_aligned 12 opt9 a_al_opt9_L12 &
run enemy_aligned 12 decide a_al_dec_L12 &
run enemy_aligned 13 opt9 a_al_opt9_L13 &
run enemy_engageable_8 10 decide a_eng_dec_L10 &
wait
