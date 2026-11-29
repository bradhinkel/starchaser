"""Browser front end: gamepad (Gamepad API) or keyboard play, streamed frames, session recording.

    source scripts/env.sh
    python -m web.app --player p1 [--port 8010] [--tps 15] [--distribution-mode hard]
    # then open http://localhost:8010 in Chrome on Windows (WSL forwards localhost)

The server owns one env and advances it at a fixed tick rate, applying the most recent input on each tick.
Every input message carries the client's timestamp; the first frame that applied it echoes it back, so the page can
show input -> frame latency (network + game step + encode + decode; display latency is not included).
Episodes are recorded exactly as game.record_human does (data/humans/<session>/epNNN.parquet).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import time
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from PIL import Image

from game.env import EnvConfig, make_env
from game.record_human import RecordingWrapper

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).parent / "static"


def build_app(args) -> FastAPI:
    app = FastAPI()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        seed = args.rand_seed if args.rand_seed is not None else int(time.time()) % 100000
        session = time.strftime("%Y%m%d-%H%M%S") + f"-{args.player}-web"
        out = ROOT / "data/humans" / session
        out.mkdir(parents=True, exist_ok=True)
        cfg = EnvConfig(num=1, distribution_mode=args.distribution_mode, start_level=args.start_level,
                        num_levels=args.num_levels, rand_seed=seed, render_hires=True)
        (out / "config.json").write_text(json.dumps(dict(cfg.__dict__, tps=args.tps, source="web")))
        env = RecordingWrapper(make_env(cfg), out, args.player, session, None)
        latest = {"action": 4, "t": None}
        paused = {"v": True}

        async def reader():
            while True:
                msg = json.loads(await sock.receive_text())
                if msg.get("type") == "input":
                    latest["action"] = int(msg["action"])
                    latest["t"] = msg.get("t")
                elif msg.get("type") == "pause":
                    paused["v"] = bool(msg["value"])

        task = asyncio.create_task(reader())
        period = 1.0 / args.tps
        nxt = time.perf_counter()
        score, ep = 0.0, 0
        try:
            while True:
                nxt += period
                if not paused["v"]:
                    echo = latest["t"]
                    latest["t"] = None
                    n_before = env.episode
                    env.act(np.array([latest["action"]], dtype=np.int32))
                    rew, _, first = env.observe()
                    score += float(rew[0])
                    done = env.episode != n_before
                    last_score = score
                    if done:
                        score = 0.0
                    rgb = env.get_info()[0]["rgb"]
                    buf = io.BytesIO()
                    Image.fromarray(rgb).save(buf, format="JPEG", quality=80)
                    await sock.send_text(json.dumps(dict(
                        type="frame", img=base64.b64encode(buf.getvalue()).decode(), echo=echo,
                        score=score, done=done, last_score=last_score if done else None,
                        episode=env.episode, scores=env.scores, step=len(env.rows))))
                await asyncio.sleep(max(0.0, nxt - time.perf_counter()))
                if nxt < time.perf_counter() - 1.0:  # fell far behind; resync instead of bursting
                    nxt = time.perf_counter()
        except WebSocketDisconnect:
            pass
        finally:
            task.cancel()
            if env.scores:
                env._summary()

    return app


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--player", required=True)
    p.add_argument("--port", type=int, default=8010)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--tps", type=int, default=15)
    p.add_argument("--distribution-mode", default="hard")
    p.add_argument("--start-level", type=int, default=0)
    p.add_argument("--num-levels", type=int, default=0)
    p.add_argument("--rand-seed", type=int, default=None)
    a = p.parse_args(argv)
    uvicorn.run(build_app(a), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
