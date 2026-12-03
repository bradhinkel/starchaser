# fearless

Weight-edited Kev 0.8B Starpilot pilot (StarChaser Run 1, Phase 8). No hooks: the behaviour is in the weights.

- Base: `checkpoints/dagger3rel/kev0.8b-starpilot-dagger3rel` (sha256 of model.safetensors `b0187bc29ed982fb...`)
- Program: `{"dir": "fear_main", "c": -1}`, layer 13, fold None
- Touched: 111 tensors, 546,145,280 parameters; new bias: ['layers.13.mlp.down_proj.bias']
- Test result: {"W1": {"weights": 0.02533532041728763, "hook": 0.02848575712143928, "passed": true}, "W2": {"weights": {"n_states": 2000, "n_aligned": 1537, "kl_calm": 0.18566822876928626, "fire_when_aligned_base": 0.39622641509433965, "fire_when_aligned_steered": 0.4085881587508133, "delta_fire_when_aligned": 0.012361743656473634, "action_change": 0.3825}, "hook": {"kl_calm": 0.19008908752063192, "delta_fire_when_aligned": 0.012361743656473634}, "passed": true}, "W4": {"baseline_50": 0.9016393442622951, "evasion_threatened": [0.937799043062201, 0.9077669902912622, 0.9207920792079208, 0.8756476683937824, 0.8777292576419214, 0.9270833333333334, 0.9481865284974094, 0.9313725490196079, 0.9025641025641026, 0.9175257731958762], "delta": [0.03615969879990588, 0.006127646028967093, 0.01915273494562575, -0.025991675868512698, -0.02391008662037364, 0.025443989071038287, 0.04654718423511428, 0.02973320475731278, 0.0009247583018074934, 0.015886428933581165], "passed": true}, "W7": {"T1_heldout": 0.02533532041728763, "T1_training": 0.02830188679245283, "kl_heldout": 0.18566822876928626, "kl_training": 0.18601281807103434, "passed": true}}
- `delta.safetensors` holds only the changed tensors (+ the new down_proj bias): load the base, then overwrite.
- The embedding is tied to the LM head in this architecture: the edited embedding also changes the (unused) LM head.
  Kev's pointer head (`head.pt`) is unchanged.
- **Load with `edit.phase8.load_edited(dir)`**, not a plain `from_pretrained`. The new bias on
  `layers.13.mlp.down_proj` is not in the stock architecture: it is stored in `full/extra_params.safetensors`,
  and a plain load silently drops it (measured: evasion 0.73 instead of about 0.18 on 150 threat states for fearless).
