import json
for l in open('runs/phase6/results.jsonl'):
    r=json.loads(l)
    if r['cmd'].startswith('patch'): print(f"{r['kind']:<11} L{r['layer']:<3} {','.join(r['positions']):<45} n {r['n']} TV(twins) {r['mean_tv_twins']:.3f} TV(twin0,patched) {r['mean_tv_twin0_patched']:.3f} TV(patched,twin1) {r['mean_tv_patched_twin1']:.3f} frac_recovered {r['frac_recovered']:.3f} (n_big {r['n_tv_gt_0p1']})")
