"""Fingerprint tensors in a safetensors file with no extra deps (bf16 read as uint16 -> float32). Ported from pac_man.

    python scripts/tensor_fingerprint.py MODEL.safetensors [NAME ...]   -> JSON
With no names: the file sha256, the tensor count, and {sha, sum, first, n} for n_names tensors spread evenly over the
sorted names (always the first and last). Later phases re-run this to prove they loaded exactly the merged weights.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys

import numpy as np


def _read_header(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return json.loads(f.read(n)), 8 + n


def tensor_stats(f, hdr, base, name):
    meta = hdr[name]
    s, e = meta["data_offsets"]
    f.seek(base + s)
    raw = f.read(e - s)
    if meta["dtype"] == "BF16":
        x = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif meta["dtype"] == "F32":
        x = np.frombuffer(raw, dtype=np.float32)
    elif meta["dtype"] == "F16":
        x = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    else:
        raise ValueError(f"{name}: dtype {meta['dtype']}")
    return {"dtype": meta["dtype"], "sha": hashlib.sha256(raw).hexdigest()[:16], "sum": float(x.astype(np.float64).sum()),
            "first": [float(v) for v in x[:4]], "n": int(x.size)}


def fingerprint_file(path, names=None, n_names: int = 6) -> dict:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    with open(path, "rb") as f:
        hdr, base = _read_header(f)
        keys = sorted(k for k in hdr if k != "__metadata__")
        if not names:
            pick = np.unique(np.linspace(0, len(keys) - 1, max(2, n_names)).round().astype(int))
            names = [keys[i] for i in pick]
        tensors = {nm: tensor_stats(f, hdr, base, nm) for nm in names}
    return {"file_sha256": h.hexdigest(), "n_tensors": len(keys), "tensors": tensors}


if __name__ == "__main__":
    print(json.dumps(fingerprint_file(sys.argv[1], sys.argv[2:] or None), indent=1))
