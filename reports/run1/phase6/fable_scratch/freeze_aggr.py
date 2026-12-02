"""Freeze aggr_main = a_fire_perp_L13 (copy of the vector, json with provenance)."""
import json, numpy as np, shutil
src = "a_fire_perp_L13"
v = np.load(f"runs/phase6/dirs/{src}.npy"); j = json.load(open(f"runs/phase6/dirs/{src}.json"))
assert abs(np.linalg.norm(v) - 1) < 1e-4
np.save("runs/phase6/dirs/aggr_main.npy", v.astype(np.float32))
j.update(method="diff-means (option-level, custom): mean twin0-twin1 difference of aggression pairs at the fire tokens "
                "(right-lane pairs at opt9 = fire-right, left-lane pairs at opt10 = fire-left; train split), "
                "then fear_main and hold_opt4_L13 projected out",
         source_direction=src,
         reproduce=["python scratch/fable/holdaxis.py f_dm_opt4_L13   # hold_opt4_L13",
                    "python scratch/fable/firedir.py 13 --save         # a_fire_L13",
                    "python scratch/fable/orth.py a_fire_L13 a_fire_perp_L13 fear_main,hold_opt4_L13"],
         pos="opt9", pos_note="read-out position for tools (fire-right token); fit on opt9 and opt10",
         midpoint_note="midpoint_c = mean of on/off projections of aggression pairs at their own-side fire token (train split)")
json.dump(j, open("runs/phase6/dirs/aggr_main.json", "w"), indent=1)
print(json.dumps(j, indent=1))
