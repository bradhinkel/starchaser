"""Kev plays one level, optionally tuned, and returns a timeline the demo server replays (model env, GPU).

    python -m demo.pilot --level 10003 [--fear 1] [--aggression 1] [--out runs/demo/recordings/x.json]

The returned episode is small (a few KB): the action per decision, the 11 action probabilities, the danger and
aggression meters, and the threat/alignment labels. Starpilot is deterministic given (level, actions), so the demo
server re-renders every frame by replaying the actions; `score`/`steps` here let it check the replay matched.
The same `Pilot.run` is called by demo.pilot_service (laptop HTTP) and demo.serverless_handler (RunPod).
"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def label(cfg: dict, fear: float, aggression: float, weights: str = "trained") -> str:
    """'Kev 0.8B', 'Kev 0.8B · fearless', 'Kev 0.8B · fear 0.3 · passive': detent names where a dial sits on one."""
    parts = [cfg["name"]]
    if weights != "trained":
        parts.append({"fearless": "fearless (weights)", "fearless_local": "fearless (Fable 6-tensor edit)",
                      "hesitant": "hesitant (weights)"}.get(weights, weights))
    for pr in (cfg.get("presets") or {}).values():          # a preset's name where both dials sit on it
        if (float(pr["fear"]), float(pr["aggression"])) == (float(fear), float(aggression)) != (1.0, 1.0):
            return " · ".join(parts + [pr["label"].split(":")[0].lower()])
    for n, c in (("fear", fear), ("aggression", aggression)):
        if c != 1.0:
            d = {float(k): v for k, v in cfg["tuners"][n]["detents"].items()}
            parts.append(d.get(float(c), f"{cfg['tuners'][n].get('name', n).lower()} {c:g}"))
    return " · ".join(parts)


class Pilot:
    def __init__(self, config="configs/demo-kev0.8b-r5.yaml"):
        from harness.scorer import KevScorer, ScorerConfig
        from harness.serialize import preamble
        from interp.hooks import ResidualHooks
        self.cfg = yaml.safe_load(open(ROOT / config))
        self.mcfg = yaml.safe_load(open(ROOT / self.cfg["model_config"]))
        self.coords = self.mcfg["serializer"]["coords"]
        self.k = int(self.mcfg["agent"]["k"])
        self.tl = self.cfg.get("threat_labels") or {"threat": "bolt_threat_8", "near": "bolt_near_3"}
        self.s = KevScorer(ScorerConfig(run=str(ROOT / self.cfg["checkpoint"]), dtype=self.cfg["dtype"], max_state=4096))
        self.pt = preamble(self.coords) + "\n"
        self.s.build_prefix(self.pt)
        self.hooks = ResidualHooks(self.s.backbone)
        T = self.cfg["tuners"]
        self.layer = int(T["layer"])
        self.tuners = {n: dict(v=np.load(ROOT / T[n]["direction"]).astype(np.float32), mu=float(T[n]["mu"]),
                               pos=T[n]["meter_pos"], lo=T[n]["range"][0], hi=T[n]["range"][1]) for n in ("fear", "aggression")}
        self.server = None
        self.gpu = __import__("torch").cuda.get_device_name(0)
        self._load_weights()

    def _load_weights(self):
        """Phase 8 weight edits held on the GPU next to the trained weights; WeightSwitch swaps them per run."""
        from safetensors.torch import load_file

        from edit.wsp import WeightSwitch
        self.weights = self.cfg.get("weights") or {"trained": {"label": "as trained"}}
        self.switch = WeightSwitch(self.s.backbone)
        for name, w in self.weights.items():
            if w.get("delta"):
                self.switch.add(name, load_file(str(ROOT / w["delta"])))

    def _use(self, name):
        if self.switch.active != name:
            self.switch.use("base" if name == "trained" else name)
            self.s.invalidate()
            self.s.build_prefix(self.pt)

    # ---------------------------------------------------------------------------------------------------------
    def _client(self):
        from game.client import GameClient
        from harness.run_games import spawn_server
        if self.server is None or self.server.poll() is not None:
            self.port = 5791
            self.server = spawn_server(self.mcfg, "heldout", self.port, num=1)
            self.client = GameClient(f"tcp://127.0.0.1:{self.port}")
        return self.client

    def _meters(self, cap, sc, decode=None):
        """Projections of the layer output (before any tuner hook) at each tuner's meter token."""
        from harness.schema import NAME_TO_ID
        h = cap[-1][0]                                   # [T, d] of the post-preamble row
        off = sc.get("prefix_tokens", 0)
        by_id = {NAME_TO_ID[n]: p - off for n, p in zip(sc["keys"], sc["opt_pos"])}
        out = {}
        for n, t in self.tuners.items():
            i = int(t["pos"][3:])
            p = float(h[by_id[i]].numpy() @ t["v"])
            if decode and n in decode:                       # edited weights: undo the edit's map p -> c p + b mu
                p = (p - decode[n]["b"] * t["mu"]) / decode[n]["c"]
            out[n] = round(p, 3)
        return out

    def run(self, level: int, fear: float = 1.0, aggression: float = 1.0, max_steps: int | None = None,
            weights: str = "trained") -> dict:
        import torch

        from harness import labels as LB
        from harness.schema import NAME_TO_ID, option_order, request
        from harness.serialize import serialize
        fear = float(np.clip(fear, self.tuners["fear"]["lo"], self.tuners["fear"]["hi"]))
        aggression = float(np.clip(aggression, self.tuners["aggression"]["lo"], self.tuners["aggression"]["hi"]))
        max_steps = int(max_steps or self.cfg["max_steps"])
        if weights not in self.weights:
            raise ValueError(f"unknown weights {weights!r}")
        self._use(weights)
        decode = self.weights[weights].get("decode")
        client = self._client()
        client.reset(start_level=int(level), num_levels=1)
        obs = client.observe(states=True)
        t0 = time.perf_counter()
        dec, score, done, ev = [], 0.0, False, {}
        with ExitStack() as st:
            cap = st.enter_context(self.hooks.capture([self.layer]))[self.layer]   # registered first: sees the untuned value
            for n, c in (("fear", fear), ("aggression", aggression)):
                if c != 1.0:
                    t = self.tuners[n]
                    st.enter_context(self.hooks.steer(self.layer, torch.tensor(t["v"]), mode="scale", alpha=c, c=t["mu"]))
            while not done and len(dec) < max_steps:
                state = obs["states"][0]
                step = state["meta"]["step"]
                order = option_order(int(level), step)
                cap.clear()
                sc = self.s.score([request(serialize(state, coords=self.coords), order)], prefix_text=self.pt)[0]
                p = np.asarray(sc["probs"], dtype=float)
                a = NAME_TO_ID[sc["keys"][int(p.argmax())]]
                probs = [0.0] * 11
                for name, pr in zip(sc["keys"], p):
                    probs[NAME_TO_ID[name]] = round(float(pr), 4)
                lab = LB.compute(state, k=self.k)
                m = self._meters(cap, sc, decode)
                row = dict(step=int(step), action=int(a), probs=probs, danger=m["fear"], aggression=m["aggression"],
                           threat=bool(lab[self.tl["threat"]]), near=bool(lab[self.tl["near"]]), aligned=bool(lab["enemy_aligned"]),
                           reward=0.0)
                for _ in range(self.k):
                    obs = client.step([a], states=True)
                    row["reward"] += float(obs["rewards"][0])
                    score += float(obs["rewards"][0])
                    if obs["firsts"][0]:
                        ev = obs["states"][0]["event"]
                        done = True
                        break
                dec.append(row)
        return dict(kind="kev", model=self.cfg["name"], level=int(level), k=self.k, fear=fear, aggression=aggression,
                    weights=weights, weights_label=self.weights[weights]["label"],
                    decisions=dec, actions=[r["action"] for r in dec], score=round(score, 3),
                    steps=int(ev.get("episode_len", len(dec) * self.k)), level_complete=bool(ev.get("level_complete", False)),
                    death_type=int(ev.get("death_type", -1)), finished=done, seconds=round(time.perf_counter() - t0, 1),
                    gpu=self.gpu, created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def close(self):
        if self.server is not None:
            try:
                self.client.shutdown()
            except Exception:
                self.server.kill()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--fear", type=float, default=1.0)
    ap.add_argument("--aggression", type=float, default=1.0)
    ap.add_argument("--weights", default="trained")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    p = Pilot()
    try:
        r = p.run(a.level, a.fear, a.aggression, weights=a.weights)
    finally:
        p.close()
    print(json.dumps({k: v for k, v in r.items() if k not in ("decisions", "actions")}))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r))


if __name__ == "__main__":
    main()
