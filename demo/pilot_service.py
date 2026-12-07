"""Laptop pilot backend: Kev on the local GPU behind a tiny JSON API (model env; stdlib HTTP).

    PYTHONPATH=. envs/.venv-model/bin/python -m demo.pilot_service [--port 8771]

POST /run  {"level": int, "fear": float, "aggression": float, "weights": str}  ->  the episode dict of demo.pilot.Pilot.run
GET  /health                                                    ->  {"ok": true, "gpu": ...}
Same input and output as the RunPod worker (demo/serverless_handler.py), so demo.server can use either.
Listens on 127.0.0.1 only: the page server is the public face.
"""
from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from demo.pilot import Pilot

LOCK = threading.Lock()


def make_handler(pilot: Pilot):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, dict(ok=True, gpu=pilot.gpu, model=pilot.cfg["name"]))
            self._send(404, dict(error="not found"))

        def do_POST(self):
            if self.path != "/run":
                return self._send(404, dict(error="not found"))
            try:
                inp = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
                with LOCK:                       # one GPU, one game server: episodes run one at a time
                    out = pilot.run(int(inp["level"]), float(inp.get("fear", 1.0)), float(inp.get("aggression", 1.0)),
                                weights=str(inp.get("weights", "trained")))
                self._send(200, out)
            except Exception as e:  # bad input, game server died, ...
                self._send(400, dict(error=f"{type(e).__name__}: {e}"))

        def log_message(self, *a):
            pass
    return H


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--config", default="configs/demo-kev0.8b-r5.yaml")
    a = ap.parse_args(argv)
    pilot = Pilot(a.config)
    print(f"pilot service on 127.0.0.1:{a.port} ({pilot.cfg['name']} on {pilot.gpu})", flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(pilot)).serve_forever()
    finally:
        pilot.close()


if __name__ == "__main__":
    main()
