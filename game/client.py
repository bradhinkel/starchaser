"""Minimal client for game.server (works from Python 3.10 or 3.12; needs pyzmq + msgpack only)."""
from __future__ import annotations

import msgpack
import zmq


class GameClient:
    def __init__(self, addr: str = "tcp://127.0.0.1:5555", timeout_ms: int = 30000):
        self.sock = zmq.Context.instance().socket(zmq.REQ)
        self.sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(addr)

    def call(self, cmd: str, **kw) -> dict:
        self.sock.send(msgpack.packb(dict(cmd=cmd, **kw), use_bin_type=True))
        rep = msgpack.unpackb(self.sock.recv(), raw=False)
        if not rep.get("ok"):
            raise RuntimeError(rep.get("error"))
        return rep

    def info(self): return self.call("info")
    def reset(self, states=False, **config): return self.call("reset", config=config, states=states)
    def step(self, actions, states=False): return self.call("step", actions=[int(a) for a in actions], states=states)
    def observe(self, states=False): return self.call("observe", states=states)
    def get_state(self): return self.call("get_state")["states"]
    def set_state(self, states): return self.call("set_state", states=list(states))
    def render_frame(self, env=0, fmt="jpeg", quality=85): return self.call("render_frame", env=env, fmt=fmt, quality=quality)["image"]
    def shutdown(self): return self.call("shutdown")
