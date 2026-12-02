"""Table of saved directions (from their json). usage: python scratch/fable/dirs.py [prefix]"""
import json, sys, glob, os
pre = sys.argv[1] if len(sys.argv) > 1 else ""
print(f"{'name':<22}{'method':<11}{'label/kind':<20}{'L':>3} {'pos':<7}{'auroc':>7}{'ctrl':>7}{'sel':>7}{'carry_tr':>9}{'carry_ho':>9}{'drop':>7}{'c':>8}{'on':>7}{'off':>7}{'sd':>6}")
for p in sorted(glob.glob("runs/phase6/dirs/%s*.json" % pre)):
    j = json.load(open(p)); ca = j.get("carry", {})
    f = lambda x: f"{x:7.3f}" if isinstance(x, (int, float)) else "      -"
    print(f"{os.path.basename(p)[:-5]:<22}{j.get('method',''):<11}{str(j.get('label', j.get('kind'))):<20}{j['layer']:>3} {j['pos']:<7}{f(j.get('auroc', j.get('test_twin_auroc')))}{f(j.get('control_auroc'))}{f(j.get('selectivity'))}  {f(ca.get('auroc_training_levels'))}  {f(ca.get('auroc_heldout_levels'))}{f(ca.get('drop'))} {f(j['midpoint_c'])}{f(j['proj_on_mean'])}{f(j['proj_off_mean'])}{j['proj_sd']:6.2f}")
