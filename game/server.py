"""Game server: owns N Starpilot envs and serves them over ZeroMQ REQ/REP with msgpack.

    python -m game.server --port 5555 --num 8 --distribution-mode hard --start-level 0 --num-levels 500 --rand-seed 0

Requests are msgpack maps {"cmd": ..., ...}; replies are maps with "ok": True or "ok": False, "error": str.
  info                         -> config, action map, num
  reset                        -> recreate the envs from the config (optionally overriding config keys)
  step     actions=[int]*N [states=True] -> rewards, firsts, level_seeds [, states: decoded sc_* export per env]
  observe  [states=True]       -> the same for the current step
  get_state                    -> states: [bytes]*N
  set_state states=[bytes]*N
  render_frame env=i fmt=jpeg|png quality=q -> image bytes of the high-res render (needs render_hires)
The game process stays on Python 3.10; model clients (3.12) connect with game.client.GameClient.
"""
from __future__ import annotations

import argparse
import io
import time

import msgpack
import numpy as np
import zmq
from PIL import Image

from game.env import ACTIONS, EnvConfig, make_env
from game.state_export import decode


class GameServer:
    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.env = make_env(cfg)
        self.last = None

    def _obs(self, states: bool = False):
        rew, _, first = self.env.observe()
        infos = self.env.get_info()
        out = dict(rewards=[float(r) for r in rew], firsts=[bool(f) for f in first],
                   level_seeds=[int(i["level_seed"]) for i in infos])
        if states:
            out["states"] = [decode(i) for i in infos]
        return out

    def handle(self, req: dict) -> dict:
        cmd = req.get("cmd")
        if cmd == "info":
            return dict(config=self.cfg.__dict__, actions={str(k): v for k, v in ACTIONS.items()}, num=self.cfg.num)
        if cmd == "reset":
            for k, v in (req.get("config") or {}).items():
                setattr(self.cfg, k, v)
            self.env = make_env(self.cfg)
            return self._obs(req.get("states", False))
        if cmd == "step":
            acts = np.asarray(req["actions"], dtype=np.int32)
            if acts.shape != (self.cfg.num,):
                raise ValueError(f"need {self.cfg.num} actions, got {acts.shape}")
            self.env.act(acts)
            return self._obs(req.get("states", False))
        if cmd == "observe":
            return self._obs(req.get("states", False))
        if cmd == "get_state":
            return dict(states=self.env.get_state())
        if cmd == "set_state":
            self.env.set_state(list(req["states"]))
            return self._obs(req.get("export", False))
        if cmd == "render_frame":
            info = self.env.get_info()[int(req.get("env", 0))]
            if "rgb" not in info:
                raise ValueError("server started without --render-hires")
            buf = io.BytesIO()
            fmt = req.get("fmt", "jpeg")
            Image.fromarray(info["rgb"]).save(buf, format=fmt.upper(), quality=int(req.get("quality", 85)))
            return dict(image=buf.getvalue(), fmt=fmt)
        raise ValueError(f"unknown cmd {cmd!r}")


def serve(server: GameServer, port: int):
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    sock.bind(f"tcp://*:{port}")
    print(f"game server on :{port}  num={server.cfg.num}", flush=True)
    while True:
        req = msgpack.unpackb(sock.recv(), raw=False)
        if req.get("cmd") == "shutdown":
            sock.send(msgpack.packb(dict(ok=True)))
            break
        t0 = time.perf_counter()
        try:
            rep = server.handle(req)
            rep["ok"] = True
        except Exception as e:  # report to the client; keep serving
            rep = dict(ok=False, error=f"{type(e).__name__}: {e}")
        rep["server_ms"] = (time.perf_counter() - t0) * 1e3
        sock.send(msgpack.packb(rep, use_bin_type=True))
    sock.close()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--num", type=int, default=1)
    p.add_argument("--distribution-mode", default="hard")
    p.add_argument("--start-level", type=int, default=0)
    p.add_argument("--num-levels", type=int, default=0)
    p.add_argument("--rand-seed", type=int, default=0)
    p.add_argument("--render-hires", action="store_true")
    a = p.parse_args(argv)
    cfg = EnvConfig(num=a.num, distribution_mode=a.distribution_mode, start_level=a.start_level,
                    num_levels=a.num_levels, rand_seed=a.rand_seed, render_hires=a.render_hires)
    serve(GameServer(cfg), a.port)


if __name__ == "__main__":
    main()
