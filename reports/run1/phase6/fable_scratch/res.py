"""Compact table of intervention results from runs/phase6/results.jsonl. usage: python scratch/fable/res.py [n_last] [on]"""
import json, sys
n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
on = sys.argv[2] if len(sys.argv) > 2 else "states"
rows = [json.loads(l) for l in open("runs/phase6/results.jsonl")]
rows = [r for r in rows if "delta" in r and r.get("on") == on][-n:]
if on == "states":
    ks = ["evasion_threat_real", "evasion_threat_twin", "evasion_safe_twin", "evasion_near", "fire_when_aligned_aligned", "fire_when_aligned_aligned_twin", "pursuit_engage", "calm_kl", "calm_action_change"]
    hd = ["ev_real", "ev_twin", "ev_safe", "ev_near", "fire_al", "fire_tw", "pursuit", "calm_kl", "calm_chg"]
else:
    ks = ["mean_score", "mean_steps", "evasion_threatened", "evasion_near", "bolt_deaths_per_1k", "pursuit_rate", "fire_when_aligned", "fire_rate", "kills_per_100", "stay_rate", "n_threat"]
    hd = ["score", "steps", "ev_thr", "ev_near", "boltd/1k", "pursuit", "fire_al", "fire_rt", "kills", "stay", "n_thr"]
print(f"{'dir':<22}{'L':>3} {'mode':<8}{'alpha':>6}{'c':>7} | " + " ".join(f"{h:>8}" for h in hd) + " | fr_al_tw_exp fr_off_tw_exp")
for r in rows:
    d, iv = r["delta"], r["intervened"]
    val = lambda k: (iv.get(k) if k in ("calm_kl", "calm_action_change") else d.get(k))
    ex = f"{iv.get('fire_rate_aligned_twin_exp', float('nan')):.3f} {iv.get('fire_rate_offset_twin_exp', float('nan')):.3f}" if on == "states" else ""
    print(f"{r['dir']:<22}{r['layer']:>3} {r['mode']:<8}{r['alpha']:>6.1f}{r['c']:>7.2f} | " + " ".join(f"{(val(k) if val(k) is not None else float('nan')):>+8.3f}" for k in ks) + " | " + ex)
