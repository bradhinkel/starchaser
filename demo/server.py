"""StarChaser demo page server (game env, CPU only): human play, Kev, Kev with Fable's tuners, recorded playback.

    source scripts/env.sh
    python -m demo.server [--port 8020] [--pilot http://127.0.0.1:8771 | --endpoint <runpod id>]
    # then open http://localhost:8020

Kev never runs here. A pilot backend plays a whole level on a GPU and returns a timeline (actions, action
probabilities, danger and aggression meters): the laptop pilot service (demo.pilot_service, the default) or a RunPod
Serverless endpoint (--endpoint, key from RUNPOD_API_KEY in the environment, never stored). This server then replays
the actions in the game, which is deterministic given (level, actions), and streams the frames with the overlays.
The side-by-side tab picks a level, then a left and a right player from the recordings on that level
(demo.record_lineup records Kev as trained, Kev fearless and the code player on held-out levels).
Every run, human or Kev, is saved as a small recording (runs/demo/recordings/*.json) and can be replayed.
The same process can run on a CPU droplet behind nginx, as the tool-router demo does.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from PIL import Image

from demo.pilot import label
from game.env import level_env

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).parent / "static"
ACTION_NAMES = ["left-down", "left", "left-up", "down", "stay", "up", "right-down", "right", "right-up", "fire-right", "fire-left"]


# ------------------------------------------------------------------------------------------------ pilot backends
class LocalPilot:
    def __init__(self, url):
        self.url = url.rstrip("/")
        self.where = "on this laptop's GPU"

    def run(self, level, fear, aggression, weights="trained"):
        req = urllib.request.Request(self.url + "/run", data=json.dumps(dict(level=level, fear=fear, aggression=aggression,
                                                                             weights=weights)).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def health(self):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=3) as r:
                return json.loads(r.read())
        except Exception as e:
            return dict(ok=False, error=f"pilot service not reachable at {self.url} ({type(e).__name__})")


class RunPodPilot:
    """RunPod Serverless endpoint running demo/serverless_handler.py (key in RUNPOD_API_KEY)."""
    def __init__(self, endpoint):
        self.base = f"https://api.runpod.ai/v2/{endpoint}"
        self.key = os.environ["RUNPOD_API_KEY"]
        self.where = "on a cloud GPU (the first run can take a couple of minutes to wake it up)"

    def _req(self, path, body=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def run(self, level, fear, aggression, weights="trained"):
        job = self._req("/run", dict(input=dict(level=level, fear=fear, aggression=aggression, weights=weights)))
        t0 = time.time()
        while time.time() - t0 < 300:
            res = self._req(f"/status/{job['id']}")
            if res.get("status") == "COMPLETED":
                return res["output"]
            if res.get("status") in ("FAILED", "CANCELLED", "TIMED_OUT"):
                raise RuntimeError(f"endpoint: {res.get('status')} {res.get('error', '')}".strip())
            time.sleep(2)
        raise RuntimeError("endpoint: no result after 300 s")

    def health(self):
        try:
            return dict(ok=True, **self._req("/health"))
        except Exception as e:
            return dict(ok=False, error=type(e).__name__)


# ------------------------------------------------------------------------------------------------ recordings
class Recordings:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, rec: dict) -> str:
        rid = rec.get("id") or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        rec["id"] = rid
        (self.root / f"{rid}.json").write_text(json.dumps(rec))
        return rid

    def get(self, rid: str) -> dict:
        p = self.root / f"{Path(rid).name}.json"
        if not p.exists():
            raise HTTPException(404, "no such recording")
        return json.loads(p.read_text())

    def list(self):
        out = []
        for p in sorted(self.root.glob("*.json"), reverse=True):
            try:
                r = json.loads(p.read_text())
            except json.JSONDecodeError:
                continue
            out.append({k: r.get(k) for k in ("id", "kind", "model", "level", "fear", "aggression", "score", "steps",
                                              "level_complete", "label", "created", "player", "death_type")})
        return out


def frame_actions(rec: dict) -> list[tuple[int, int | None]]:
    """(game action, decision index or None) per frame."""
    if rec["kind"] == "human":
        return [(int(a), None) for a in rec["actions"]]
    return [(int(a), i) for i, a in enumerate(rec["actions"]) for _ in range(int(rec["k"]))]


def jpeg(rgb) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------------------------------------ app
def build_app(a) -> FastAPI:
    app = FastAPI()
    cfg = yaml.safe_load(open(ROOT / a.config))
    mcfg = yaml.safe_load(open(ROOT / cfg["model_config"]))
    mode = mcfg["game"]["distribution_mode"]
    pilot = RunPodPilot(a.endpoint) if a.endpoint else LocalPilot(a.pilot)
    recs = Recordings(ROOT / a.recordings)
    busy = asyncio.Lock()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/info")
    def info():
        T = cfg["tuners"]
        return dict(model=cfg["name"], levels=cfg["levels"], k=int(mcfg["agent"]["k"]), tps=a.tps, actions=ACTION_NAMES,
                    where=pilot.where, tuners={n: dict(range=T[n]["range"], detents=T[n]["detents"], name=T[n].get("name", n.title()),
                                                      meter=T[n].get("meter")) for n in ("fear", "aggression")},
                    presets=cfg.get("presets") or {},
                    weights={k: w["label"] for k, w in (cfg.get("weights") or {"trained": {"label": "as trained"}}).items()})

    @app.get("/api/health")
    def health():
        return pilot.health()

    @app.get("/api/recordings")
    def recordings():
        return recs.list()

    @app.get("/api/lineup")
    def lineup():
        """demo.record_lineup's index: per-level scores and the featured levels (empty if not recorded)."""
        p = ROOT / "runs/demo/lineup.json"
        return json.loads(p.read_text()) if p.exists() else {}

    @app.post("/api/kev")
    async def kev(body: dict):
        try:
            level = int(body["level"])
            fear, aggression = float(body.get("fear", 1.0)), float(body.get("aggression", 1.0))
            weights = str(body.get("weights", "trained"))
        except (KeyError, ValueError):
            raise HTTPException(400, "level, fear, aggression, weights")
        if weights not in (cfg.get("weights") or {"trained": None}):
            raise HTTPException(400, "unknown weights")
        if level not in cfg["levels"] and not a.any_level:
            raise HTTPException(400, "level not offered")
        async with busy:                                   # one episode at a time on the GPU
            try:
                rec = await asyncio.to_thread(pilot.run, level, fear, aggression, weights)
            except Exception as e:
                raise HTTPException(502, f"pilot: {type(e).__name__}: {e}")
        if "error" in rec:
            raise HTTPException(502, rec["error"])
        rec["label"] = label(cfg, fear, aggression, weights)
        rid = recs.save(rec)
        return dict(id=rid, score=rec["score"], steps=rec["steps"], seconds=rec["seconds"], level_complete=rec["level_complete"])

    @app.websocket("/ws/replay/{rid}")
    async def replay(sock: WebSocket, rid: str):
        await sock.accept()
        rec = recs.get(rid)
        env = level_env(int(rec["level"]), distribution_mode=mode, render_hires=True)
        frames = frame_actions(rec)
        state = {"paused": sock.query_params.get("paused") == "1", "speed": 1.0}   # compare view starts both paused

        async def reader():
            while True:
                m = json.loads(await sock.receive_text())
                if m.get("type") == "pause":
                    state["paused"] = bool(m["value"])
                elif m.get("type") == "speed":
                    state["speed"] = float(np.clip(m["value"], 0.25, 4))

        task = asyncio.create_task(reader())
        score, done, n = 0.0, False, 0
        try:
            await sock.send_text(json.dumps(dict(type="meta", recording={k: v for k, v in rec.items() if k not in ("decisions", "actions")},
                                                 n_frames=len(frames))))
            await sock.send_text(json.dumps(dict(type="frame", img=jpeg(env.get_info()[0]["rgb"]), score=0, frame=0)))
            for act, di in frames:
                while state["paused"]:
                    await asyncio.sleep(0.05)
                t0 = time.perf_counter()
                env.act(np.array([act], dtype=np.int32))
                rew, _, first = env.observe()
                score += float(rew[0])
                n += 1
                done = bool(first[0])
                msg = dict(type="frame", score=round(score, 2), frame=n, action=act)
                if not done:
                    msg["img"] = jpeg(env.get_info()[0]["rgb"])
                if di is not None:
                    d = rec["decisions"][di]
                    msg.update(decision=di, probs=d["probs"], danger=d["danger"], aggression=d["aggression"],
                               threat=d["threat"], near=d["near"], aligned=d["aligned"])
                await sock.send_text(json.dumps(msg))
                if done:
                    break
                await asyncio.sleep(max(0.0, 1.0 / (a.tps * state["speed"]) - (time.perf_counter() - t0)))
            ok = abs(score - float(rec["score"])) < 1e-6 and done == bool(rec.get("finished", True))
            await sock.send_text(json.dumps(dict(type="end", score=round(score, 2), frames=n, recorded_score=rec["score"], verified=ok)))
        except WebSocketDisconnect:
            pass
        finally:
            task.cancel()

    @app.websocket("/ws/human")
    async def human(sock: WebSocket):
        await sock.accept()
        level = int(sock.query_params.get("level", cfg["levels"][0]))
        if level not in cfg["levels"] and not a.any_level:
            await sock.close(code=4000)
            return
        env = level_env(level, distribution_mode=mode, render_hires=True)
        latest = {"action": 4}
        state = {"paused": True}
        actions, score = [], 0.0

        async def reader():
            while True:
                m = json.loads(await sock.receive_text())
                if m.get("type") == "input":
                    latest["action"] = int(np.clip(int(m["action"]), 0, 10))
                elif m.get("type") == "pause":
                    state["paused"] = bool(m["value"])

        task = asyncio.create_task(reader())
        try:
            await sock.send_text(json.dumps(dict(type="frame", img=jpeg(env.get_info()[0]["rgb"]), score=0, frame=0)))
            period, nxt = 1.0 / a.tps, time.perf_counter()
            while len(actions) < a.max_human_frames:
                nxt += period
                if not state["paused"]:
                    act = latest["action"]
                    env.act(np.array([act], dtype=np.int32))
                    rew, _, first = env.observe()
                    score += float(rew[0])
                    actions.append(act)
                    done = bool(first[0])
                    msg = dict(type="frame", score=round(score, 2), frame=len(actions), action=act)
                    if not done:
                        msg["img"] = jpeg(env.get_info()[0]["rgb"])
                    await sock.send_text(json.dumps(msg))
                    if done:
                        break
                await asyncio.sleep(max(0.0, nxt - time.perf_counter()))
                if nxt < time.perf_counter() - 1.0:
                    nxt = time.perf_counter()
            done = len(actions) > 0
            if done:
                rid = recs.save(dict(kind="human", model="Human", label="Human", level=level, k=1, actions=actions,
                                     score=round(score, 3), steps=len(actions), finished=len(actions) < a.max_human_frames,
                                     level_complete=None, created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
                await sock.send_text(json.dumps(dict(type="end", score=round(score, 2), frames=len(actions), id=rid)))
        except WebSocketDisconnect:
            pass
        finally:
            task.cancel()

    return app


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8020)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--config", default="configs/demo-kev0.8b-r5.yaml")
    p.add_argument("--pilot", default="http://127.0.0.1:8771", help="laptop pilot service URL")
    p.add_argument("--endpoint", default=None, help="RunPod Serverless endpoint id (needs RUNPOD_API_KEY)")
    p.add_argument("--recordings", default="runs/demo/recordings")
    p.add_argument("--tps", type=int, default=15)
    p.add_argument("--max-human-frames", type=int, default=3000)
    p.add_argument("--any-level", action="store_true", help="allow levels outside the config's demo list (local use)")
    a = p.parse_args(argv)
    uvicorn.run(build_app(a), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
