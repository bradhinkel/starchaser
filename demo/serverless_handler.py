"""RunPod Serverless worker for the StarChaser demo (cloud version of demo.pilot_service; not built or deployed yet).

Input:  {"level": int, "fear": float, "aggression": float, "weights": "trained"|"fearless"|...}
Output: the episode dict of demo.pilot.Pilot.run (actions, probabilities, meters, score) or {"error": str}

The image needs both Python envs: the model env (torch, Kev) runs this handler, and the game env (procgen,
Python 3.10, via micromamba) runs the game server subprocess that demo.pilot spawns. The checkpoint and the two
direction files are copied in at build time (paths from configs/demo-kev0.8b.yaml).
"""
from __future__ import annotations

import runpod

from demo.pilot import Pilot

PILOT = Pilot()


def handler(job):
    inp = job.get("input") or {}
    try:
        return PILOT.run(int(inp["level"]), float(inp.get("fear", 1.0)), float(inp.get("aggression", 1.0)),
                                weights=str(inp.get("weights", "trained")))
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
