"""game.server over a real ZeroMQ socket: step, state round-trip, frame render, and IPC round-trip time."""
import threading
import time

import numpy as np

from game.client import GameClient
from game.env import EnvConfig
from game.server import GameServer, serve


def test_server_roundtrip():
    port = 5599
    srv = GameServer(EnvConfig(num=4, num_levels=10, render_hires=True))
    th = threading.Thread(target=serve, args=(srv, port), daemon=True)
    th.start()
    c = GameClient(f"tcp://127.0.0.1:{port}")
    assert c.info()["num"] == 4
    rng = np.random.default_rng(0)
    for _ in range(20):
        c.step(rng.integers(0, 15, size=4))
    states = c.get_state()
    acts = [rng.integers(0, 15, size=4) for _ in range(30)]
    a = [c.step(x) for x in acts]
    c.set_state(states)
    b = [c.step(x) for x in acts]
    strip = lambda r: (r["rewards"], r["firsts"], r["level_seeds"])
    assert [strip(x) for x in a] == [strip(x) for x in b]
    img = c.render_frame(env=1)
    assert img[:2] == b"\xff\xd8"  # JPEG
    t0 = time.perf_counter()
    for _ in range(200):
        c.call("observe")
    rtt_ms = (time.perf_counter() - t0) / 200 * 1e3
    print(f"IPC observe round trip {rtt_ms:.3f} ms")
    assert rtt_ms < 5
    c.shutdown()
    th.join(timeout=5)
