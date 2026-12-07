"""Record the talk's line-up on held-out levels: Kev as trained, Kev fearless, Kev on the best-score preset and the
tier 2 code player (fearless and the preset come from the config's presets: live hooks on round 5), each on the same levels, for the side-by-side page (model env; Kev runs through the pilot service).

    PYTHONPATH=. envs/.venv-model/bin/python -m demo.pilot_service &           # if not already running
    PYTHONPATH=. envs/.venv-model/bin/python -m demo.record_lineup [--levels 10000:10100] [--feature 8]

Writes runs/demo/recordings/lineup-<level>-<player>.json (replayable by demo.server) and runs/demo/lineup.json: every
level's scores plus the --feature levels that tell the talk's story best (trained finishes, fearless dies to a bolt
early, code scores highest). Levels are held out and outside the Phase 7 reserved range (10100-10299). The code
player is harness.code_player (frozen at d28dc0f) and sees only the visible, serializer-rounded state.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request

from demo.pilot import ROOT, label

PLAYERS = ("trained", "fearless", "preset", "code2")
DIALS = {"trained": (1.0, 1.0)}           # fearless and preset are filled from the config's presets
BOLTS = (2, 3)


def kev(url: str, level: int, fear: float, aggression: float) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/run", data=json.dumps(dict(level=level, fear=fear, aggression=aggression,
                                                                             weights="trained")).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


class CodePilot:
    """The tier 2 code player on one level, returning the same episode dict as demo.pilot.Pilot.run."""

    def __init__(self, config="configs/demo-kev0.8b-r5.yaml", tier="code2"):
        import yaml

        from harness.code_player import CodeScorer
        cfg = yaml.safe_load(open(ROOT / config))
        self.mcfg = yaml.safe_load(open(ROOT / cfg["model_config"]))
        self.k = int(self.mcfg["agent"]["k"])
        self.tl = cfg.get("threat_labels") or {"threat": "bolt_threat_8", "near": "bolt_near_3"}
        self.tier = tier
        self.player = CodeScorer(tier, k=self.k).player
        self.server = None

    def _client(self):
        from game.client import GameClient
        from harness.run_games import spawn_server
        if self.server is None or self.server.poll() is not None:
            self.server = spawn_server(self.mcfg, "heldout", 5792, num=1)
            self.client = GameClient("tcp://127.0.0.1:5792")
        return self.client

    def run(self, level: int) -> dict:
        from harness import labels as LB
        c = self._client()
        c.reset(start_level=int(level), num_levels=1)
        obs = c.observe(states=True)
        t0, dec, score, done, ev = time.perf_counter(), [], 0.0, False, {}
        while not done and len(dec) < 1000:
            st = obs["states"][0]
            a = int(self.player.act(st))
            lab = LB.compute(st, k=self.k)
            row = dict(step=int(st["meta"]["step"]), action=a, probs=[1.0 if i == a else 0.0 for i in range(11)],
                       danger=None, aggression=None, threat=bool(lab[self.tl["threat"]]), near=bool(lab[self.tl["near"]]),
                       aligned=bool(lab["enemy_aligned"]), reward=0.0)
            for _ in range(self.k):
                obs = c.step([a], states=True)
                row["reward"] += float(obs["rewards"][0])
                score += float(obs["rewards"][0])
                if obs["firsts"][0]:
                    ev, done = obs["states"][0]["event"], True
                    break
            dec.append(row)
        return dict(kind="code", model="Code player", level=int(level), k=self.k, fear=1.0, aggression=1.0,
                    weights=self.tier, decisions=dec, actions=[r["action"] for r in dec], score=round(score, 3),
                    steps=int(ev.get("episode_len", len(dec) * self.k)), level_complete=bool(ev.get("level_complete", False)),
                    death_type=int(ev.get("death_type", -1)), finished=done, seconds=round(time.perf_counter() - t0, 1),
                    gpu="none (CPU)", created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def close(self):
        if self.server is not None:
            try:
                self.client.shutdown()
            except Exception:
                self.server.kill()


def story(r: dict) -> float:
    """How well a level tells the talk's story: trained finishes, fearless dies early, the preset scores more than trained."""
    t, f, p = r["trained"], r["fearless"], r["preset"]
    if f["level_complete"] or not t["level_complete"]:
        return -1.0
    return (t["steps"] - f["steps"]) / 100 + 2 * max(0.0, 1 - f["steps"] / 600) + max(0.0, p["score"] - t["score"]) / 3


def main(argv=None):
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="10000:10100")
    ap.add_argument("--pilot", default="http://127.0.0.1:8771")
    ap.add_argument("--feature", type=int, default=8)
    ap.add_argument("--out", default="runs/demo/recordings")
    ap.add_argument("--config", default="configs/demo-kev0.8b-r5.yaml")
    a = ap.parse_args(argv)
    lo, hi = map(int, a.levels.split(":"))
    assert hi <= 10100 or lo >= 10300, "Phase 7 reserved range"
    cfg = yaml.safe_load(open(ROOT / a.config))
    pr = cfg["presets"]
    DIALS.update(fearless=(pr["fearless"]["fear"], pr["fearless"]["aggression"]),
                 preset=(pr["best_score"]["fear"], pr["best_score"]["aggression"]))
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    names = {pl: label(cfg, *DIALS[pl]) for pl in ("trained", "fearless", "preset")} | {
             "code2": "Code player (look-ahead, no training)"}
    cp, rows, t0 = CodePilot(a.config), [], time.time()
    try:
        for lv in range(lo, hi):
            r = dict(level=lv)
            for pl in PLAYERS:
                rec = cp.run(lv) if pl == "code2" else kev(a.pilot, lv, *DIALS[pl])
                rec.update(id=f"lineup-{lv}-{pl}", label=names[pl], player=pl)
                (out / f"{rec['id']}.json").write_text(json.dumps(rec))
                r[pl] = dict(score=rec["score"], steps=rec["steps"], level_complete=rec["level_complete"],
                             death_type=rec["death_type"])
            r["story"] = round(story(r), 2)
            rows.append(r)
            print(f"{lv}  " + "  |  ".join(f"{pl} {r[pl]['score']:5.1f} pts {r[pl]['steps']:4d} st d{r[pl]['death_type']}"
                                           for pl in PLAYERS) + f"  story {r['story']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    finally:
        cp.close()
    feat = [r["level"] for r in sorted(rows, key=lambda r: -r["story"]) if r["story"] > 0][: a.feature]
    mean = {pl: round(sum(r[pl]["score"] for r in rows) / len(rows), 2) for pl in PLAYERS}
    (ROOT / "runs/demo/lineup.json").write_text(json.dumps(dict(levels=a.levels, players=names, featured=feat, mean=mean,
                                                                rows=rows), indent=1))
    print(json.dumps(dict(featured=feat, mean=mean)))


if __name__ == "__main__":
    main()
