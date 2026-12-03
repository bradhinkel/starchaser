# hesitant

Weight-edited Kev 0.8B Starpilot pilot (StarChaser Run 1, Phase 8). No hooks: the behaviour is in the weights.

- Base: `checkpoints/dagger3rel/kev0.8b-starpilot-dagger3rel` (sha256 of model.safetensors `b0187bc29ed982fb...`)
- Program: `{"dir": "aggr_main", "c": -4}`, layer 13, fold True
- Touched: 111 tensors, 546,145,280 parameters; new bias: ['layers.13.mlp.down_proj.bias']
- Test result: {"w_aggr_c-4": {"metric": "fire_when_aligned", "delta_weights": -0.13460167953270538, "delta_hook": -0.14014093318911514, "diff": 0.005539253656409754, "passed": true, "weights": 0.22806299856821435, "hook": 0.2225237449118046, "base": 0.36266467810091974, "score_weights": 9.13, "score_hook": 7.7}}
- `delta.safetensors` holds only the changed tensors (+ the new down_proj bias): load the base, then overwrite.
- The embedding is tied to the LM head in this architecture: the edited embedding also changes the (unused) LM head.
  Kev's pointer head (`head.pt`) is unchanged.
- **Load with `edit.phase8.load_edited(dir)`**, not a plain `from_pretrained`. The new bias on
  `layers.13.mlp.down_proj` is not in the stock architecture: it is stored in `full/extra_params.safetensors`,
  and a plain load silently drops it (measured: evasion 0.73 instead of about 0.18 on 150 threat states for fearless).
