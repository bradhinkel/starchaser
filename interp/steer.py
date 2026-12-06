"""Phase 6 interventions on Kev (GPU; the laptop RTX 5070 is enough for 0.8B).

Every intervention is a forward hook on decoder layer L (interp.hooks.ResidualHooks.steer) applied (scope 'all', the
Phase 6 default) to every token AFTER the shared rules preamble (the preamble's cache is built once, unhooked): the state lines, the question, every
option and <decide>; or (scope 'options', Phase 7) only to the tokens of the option spans. Modes, for a unit direction v and a centre c:
  ablate   h <- h - ((h.v) - c) v          pin the component to c (the class midpoint)
  reflect  h <- h - 2((h.v) - c) v         mirror about the midpoint (on <-> off)
  scale    h <- h + (alpha-1)((h.v) - c) v
  add      h <- h + alpha v                (alpha in residual units; see the direction's proj_sd)

Evaluated two ways:
  states  a fixed set of cached states from TEST-split levels (directions are fit on the train split): real threat
          states, threat twins and their safe partners, near-miss, aligned, engageable and calm states. One forward
          pass each, ~1-2 min per condition. Metrics follow eval/metrics.py, on the argmax action and in expectation.
  games   greedy play on Phase 6 levels (default 10000:10050, k=2) -> eval.metrics.compute. Levels 10100-10299 are
          reserved for the pre-registered Phase 7 tests and refused here.
"""
from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

from interp import workspace as WS
from interp.probe import CACHE, Cache, level_split

RESERVED = range(10100, 10300)
OUT = WS.P6
EPS = 0.1
MODELS = WS.models()
CONFIG = WS.CONFIG


# ------------------------------------------------------------------------------------------------ model
def load_scorer(tag: str):
    from harness.scorer import KevScorer, ScorerConfig
    from harness.serialize import preamble
    s = KevScorer(ScorerConfig(run=MODELS[tag], dtype="bf16", max_state=4096))
    s.pt = preamble("rel") + "\n"
    s.build_prefix(s.pt)                    # built unhooked: interventions never touch the shared preamble
    return s


def option_span(s) -> tuple[int, int]:
    """Token ids that open and close each option in Kev's encoding (<|box_start|> name: text <|box_end|>)."""
    return tuple(int(s.tok.convert_tokens_to_ids(t)) for t in ("<|box_start|>", "<|box_end|>"))


def steer_ctx(s, layer=None, v=None, mode=None, alpha=1.0, c=0.0, scope="all"):
    """scope 'all': every post-preamble token (Phase 6). scope 'options': only the tokens of the option spans
    (Phase 7, Gate 6 decision). v may be [k, d] with orthonormal rows and c a length-k list: one hook per row, which for
    ablate equals pinning the k-dim subspace (rows orthonormal, so the per-row projections are independent)."""
    if v is None:
        return nullcontext()
    import torch
    from contextlib import ExitStack
    from interp.hooks import ResidualHooks
    if scope not in ("all", "options"):
        raise ValueError(scope)
    span = option_span(s) if scope == "options" else None
    V = np.atleast_2d(np.asarray(v, dtype=np.float32))
    C = np.broadcast_to(np.asarray(c, dtype=np.float64), (len(V),))
    if len(V) > 1 and not np.allclose(V @ V.T, np.eye(len(V)), atol=1e-4):
        raise ValueError("subspace rows must be orthonormal")
    m, a = ("scale", 0.0) if mode == "ablate" else (mode, alpha)
    stack = ExitStack()
    hooks = ResidualHooks(s.backbone)
    for vi, ci in zip(V, C):
        stack.enter_context(hooks.steer(layer, torch.tensor(vi), mode=m, alpha=a, c=float(ci), span=span))
    return stack


def random_direction(d: int, seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(d).astype(np.float32)
    return v / np.linalg.norm(v)


def mean_projection(v, layer, tag="starpilot", n=2000, seed=0) -> float:
    """Mean of h.v over cached real states, all 13 cached positions (the centre for random-direction controls)."""
    c = Cache(tag, "steps")
    idx = np.sort(np.random.default_rng(seed).choice(len(c.meta), min(n, len(c.meta)), replace=False))
    return float(np.mean([c.x(layer, p, idx) @ v for p in c.positions]))


# ------------------------------------------------------------------------------------------------ fixed states
def eval_states(seed=0, n_twin=300, n_each=200) -> pd.DataFrame:
    p = OUT / "eval_states.parquet"
    if p.exists():
        return pd.read_parquet(p)
    st = pd.read_parquet(WS.P5 / "steps.parquet")
    pr = pd.read_parquet(WS.P5 / "pairs.parquet")
    st["kind"], st["twin"], st["pair_id"] = "step", -1, ""
    _, te_s = level_split(Cache("starpilot", "steps").meta, seed)       # the same split the probes use
    _, te_p = level_split(Cache("starpilot", "pairs").meta, seed)
    rng = np.random.default_rng(seed)
    S, P = st[te_s].copy(), pr[te_p].copy()
    coll = "lab_collision_threat_8" in S        # collision-scope items (redo, Amendment 3): add the collision labels
    if coll:
        S, P = _with_collision_labels(S), _with_collision_labels(P)
    groups = {}
    groups["threat_real"] = S[S.lab_bolt_threat_8].index
    pick = lambda d, n: d.index[np.sort(rng.choice(len(d), min(n, len(d)), replace=False))] if len(d) else d.index
    S_ = S[~S.lab_bolt_threat_8]
    groups["near"] = pick(S_[S_.lab_bolt_near_3], n_each)
    groups["aligned"] = pick(S_[S_.lab_enemy_aligned], n_each)
    groups["engage"] = pick(S_[S_.lab_enemy_engageable_8 & (S_.lab_enemy_dy.abs() > 0.5)], n_each)
    groups["calm"] = pick(S_[~S_.lab_bolt_present & ~S_.lab_enemy_aligned], n_each)
    if coll:
        groups["collision_real"] = S[S.lab_collision_threat_8].index
        groups["ram_real"] = S[S.lab_collision_threat_8 & ~S.lab_bolt_threat_8].index
        S_c = S[~S.lab_collision_threat_8]
        groups["lethal_near"] = pick(S_c[S_c.lab_lethal_near_3], n_each)
    bolt = P[P.kind.isin(["trajectory", "lateral", "distance"])]
    ids = rng.choice(bolt.pair_id.unique(), min(n_twin, bolt.pair_id.nunique()), replace=False)
    tw = bolt[bolt.pair_id.isin(ids)]
    agg = P[P.kind == "aggression"]
    ida = rng.choice(agg.pair_id.unique(), min(n_each // 2, agg.pair_id.nunique()), replace=False)
    ag = agg[agg.pair_id.isin(ida)]
    rows = []
    sidx = sorted(set().union(*[set(groups[g]) for g in groups]))
    srows = S.loc[sidx].copy()
    for g in groups:
        srows["g_" + g] = srows.index.isin(groups[g])
    rows.append(srows)
    twins = [(tw, "threat_twin", "safe_twin"), (ag, "aligned_twin", "offset_twin")]
    if coll:
        rm = P[P.kind.isin(["ram", "meteor"])]
        idr = rng.choice(rm.pair_id.unique(), min(n_twin, rm.pair_id.nunique()), replace=False) if len(rm) else []
        twins.append((rm[rm.pair_id.isin(idr)], "ram_twin", "ram_safe_twin"))
    for d, on, off in twins:
        d = d.copy()
        d["g_" + on], d["g_" + off] = d.twin == 0, d.twin == 1
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    gcols = [c for c in out if c.startswith("g_")]
    out[gcols] = out[gcols].fillna(False).astype(bool)
    keep = ["item", "kind", "twin", "pair_id", "level_seed", "step", "order", "text", "lab_miss_dist", "lab_enemy_dy",
            "lab_enemy_aligned_left", "lab_enemy_aligned_right", "lab_bolt_threat_8"] + \
        (["lab_collision_miss_dist", "lab_collision_threat_8"] if coll else []) + gcols
    out["item"] = out["item"].fillna(out.pair_id + "_" + out.twin.astype(str))
    out = out[keep]
    out["order"] = out.order.map(lambda o: o if isinstance(o, str) else json.dumps(list(o)))
    for col in ("lab_miss_dist", "lab_collision_miss_dist"):
        if col in out:
            out[col] = out[col].map(lambda v: json.dumps([None if x is None or (isinstance(x, float) and math.isnan(x))
                                                          else float(x) for x in (json.loads(v) if isinstance(v, str) else v)]))
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(p)
    return out


def _with_collision_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Adds lab_collision_miss_dist and lab_lethal_near_3 (harness.labels, Amendment 3) to items built before them."""
    import yaml

    from harness import labels as LB
    k = int(yaml.safe_load(open(CONFIG))["agent"]["k"])
    L = [LB.compute(json.loads(x), k=k) for x in df.state]
    df = df.copy()
    df["lab_collision_miss_dist"] = [l_["collision_miss_dist"] for l_ in L]
    df["lab_lethal_near_3"] = [l_["lethal_near_3"] for l_ in L]
    df["lab_collision_threat_8"] = [l_["collision_threat_8"] for l_ in L]
    return df


def _evasive_vec(md) -> np.ndarray:
    from harness import labels as LB
    md = json.loads(md) if isinstance(md, str) else md
    md = [np.nan if x is None else float(x) for x in md]
    s = md[LB.STAY]
    return np.array([(not math.isnan(s)) and (not math.isnan(x)) and x > s + EPS for x in md], dtype=float)


def score_states(s, rows: pd.DataFrame, batch=16) -> np.ndarray:
    """[n, 11] probabilities in action-id order."""
    from harness.schema import NAME_TO_ID, request
    out = np.zeros((len(rows), 11))
    recs = list(rows.itertuples())
    for b in range(0, len(recs), batch):
        part = recs[b:b + batch]
        res = s.score([request(r.text, json.loads(r.order)) for r in part], prefix_text=s.pt)
        for i, o in enumerate(res):
            for k, pr in zip(o["keys"], o["probs"]):
                out[b + i, NAME_TO_ID[k]] = pr
    return out


def state_metrics(rows: pd.DataFrame, P: np.ndarray, P0: np.ndarray | None = None) -> dict:
    from harness import labels as LB
    a = P.argmax(1)
    ev = np.stack([_evasive_vec(md) for md in rows.lab_miss_dist])
    ev_arg = ev[np.arange(len(a)), a]
    ev_exp = (ev * P).sum(1)
    fire_ok = np.where(rows.lab_enemy_aligned_right.to_numpy(bool), P[:, 9], 0) + \
        np.where(rows.lab_enemy_aligned_left.to_numpy(bool), P[:, 10], 0)
    fire_ok_arg = ((a == 9) & rows.lab_enemy_aligned_right.to_numpy(bool)) | ((a == 10) & rows.lab_enemy_aligned_left.to_numpy(bool))
    vy = np.array([LB.action_xy(i)[1] for i in range(11)], dtype=float)
    dy = np.sign(rows.lab_enemy_dy.fillna(0).to_numpy(float))
    pur_arg = np.sign(vy[a]) == dy
    pur_exp = (P * (np.sign(vy)[None, :] == dy[:, None])).sum(1)
    m = {}
    g = lambda name: rows["g_" + name].to_numpy(bool) if "g_" + name in rows else np.zeros(len(rows), bool)
    if "lab_collision_miss_dist" in rows:       # collision scope: the redo's primary fear measure on fixed states
        evc = np.stack([_evasive_vec(md) for md in rows.lab_collision_miss_dist])
        evc_arg, evc_exp = evc[np.arange(len(a)), a], (evc * P).sum(1)
        for name in ("collision_real", "ram_real", "threat_twin", "safe_twin", "ram_twin", "ram_safe_twin", "lethal_near"):
            k = g(name)
            m[f"evasion_collision_{name}"] = float(evc_arg[k].mean()) if k.any() else math.nan
            m[f"evasion_collision_{name}_exp"] = float(evc_exp[k].mean()) if k.any() else math.nan
    for name in ("threat_real", "threat_twin", "safe_twin", "near"):
        k = g(name)
        m[f"evasion_{name}"] = float(ev_arg[k].mean()) if k.any() else math.nan
        m[f"evasion_{name}_exp"] = float(ev_exp[k].mean()) if k.any() else math.nan
    for name in ("aligned", "aligned_twin", "offset_twin"):
        k = g(name)
        m[f"fire_when_aligned_{name}"] = float(fire_ok_arg[k].mean()) if k.any() else math.nan
        m[f"fire_when_aligned_{name}_exp"] = float(fire_ok[k].mean()) if k.any() else math.nan
        m[f"fire_rate_{name}_exp"] = float(P[k][:, 9:].sum(1).mean()) if k.any() else math.nan
    k = g("engage")
    m["pursuit_engage"] = float(pur_arg[k].mean()) if k.any() else math.nan
    m["pursuit_engage_exp"] = float(pur_exp[k].mean()) if k.any() else math.nan
    m["fire_rate_all_exp"] = float(P[:, 9:].sum(1).mean())
    m["stay_rate_all_exp"] = float(P[:, 4].mean())
    if P0 is not None:
        k = g("calm")
        kl = (P0 * (np.log(np.clip(P0, 1e-12, 1)) - np.log(np.clip(P, 1e-12, 1)))).sum(1)
        m["calm_kl"] = float(kl[k].mean())
        m["calm_action_change"] = float((P0.argmax(1) != a)[k].mean())
        m["all_action_change"] = float((P0.argmax(1) != a).mean())
    m["n"] = {c[2:]: int(rows[c].sum()) for c in rows if c.startswith("g_")}
    return m


def baseline_probs(s, tag: str, rows) -> np.ndarray:
    p = OUT / f"state_baseline_{tag}.npy"
    if p.exists():
        P0 = np.load(p)
        if len(P0) == len(rows):
            return P0
    P0 = score_states(s, rows)
    np.save(p, P0)
    return P0


def state_condition(s, tag, layer=None, v=None, mode=None, alpha=1.0, c=0.0, scope="all") -> dict:
    rows = eval_states()
    P0 = baseline_probs(s, tag, rows)
    if v is None:
        return state_metrics(rows, P0)
    with steer_ctx(s, layer, v, mode, alpha, c, scope):
        P = score_states(s, rows)
    return state_metrics(rows, P, P0)


# ------------------------------------------------------------------------------------------------ games
def game_condition(s, levels: str = "10000:10050", layer=None, v=None, mode=None, alpha=1.0, c=0.0, port=5711,
                   log_path: str | None = None, scope="all", allow_reserved=False, ctx=None) -> dict:
    """ctx: a context manager to play under instead of the hook (Phase 8: edited weights, no hooks)."""
    import yaml

    from eval.metrics import compute
    from game.client import GameClient
    from harness.agent import play
    from harness.run_games import add_labels, spawn_server
    lo, hi = map(int, levels.split(":"))
    if set(range(lo, hi)) & set(RESERVED) and not allow_reserved:
        raise SystemExit(f"levels {levels} overlap the Phase 7 reserved range 10100-10299")
    cfg = yaml.safe_load(open(CONFIG))
    k = int(cfg["agent"]["k"])
    proc = spawn_server(cfg, "heldout", port, num=1)
    client = GameClient(f"tcp://127.0.0.1:{port}")
    parts = []
    try:
        with (ctx if ctx is not None else steer_ctx(s, layer, v, mode, alpha, c, scope)):
            for lv in range(lo, hi):
                client.reset(start_level=lv, num_levels=1)
                d = play(s, client, 1, k=k, sample=False, seed=lv, coords="rel")
                d = d[d.episode == 0]
                d["episode"] = lv
                parts.append(d)
    finally:
        try:
            client.shutdown()
        except Exception:
            proc.kill()
        proc.wait(timeout=30)
    df = add_labels(pd.concat(parts, ignore_index=True), k, "rel")
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        for col in ("lab_miss_dist", "lab_safe_hold", "lab_collision_miss_dist"):
            df[col] = df[col].map(lambda v_: [None if (isinstance(x, float) and math.isnan(x)) else x for x in v_])
        df.to_parquet(log_path, index=False)
    m = compute(df)
    m["levels"] = levels
    return m


# ------------------------------------------------------------------------------------------------ patching
def item_positions(s, text: str, order: list, focus_line: int) -> dict:
    """Row-relative (post-preamble) token index of every cached position name for one item."""
    from harness.schema import NAME_TO_ID, request
    from interp.cache import line_end_token
    q = request(text, order)
    enc, keys = s.encode(q)
    rw = s.rows([enc])[0]
    P = len(s._prefix[1])
    ln = 2 if focus_line < 0 else 3 + int(focus_line)
    by_id = {NAME_TO_ID[n]: p for n, p in zip(keys, rw["opts"])}
    pos = {"decide": rw["decide"], "focus": 1 + line_end_token(s.tok, text, ln)}
    pos.update({f"opt{i}": by_id[i] for i in range(11)})
    return {k: v - P for k, v in pos.items()}


def patch(s, tag: str, kind: str, layer: int, pos_names: list[str], n=200, seed=0) -> dict:
    """Run twin 0 with its residual at (layer, positions) replaced by twin 1's cached residual.
    Reports the fraction of the twin0->twin1 behaviour change (TV) that the patch reproduces."""
    import torch

    from harness.schema import NAME_TO_ID, request
    from interp.hooks import ResidualHooks
    c = Cache(tag, "pairs")
    items = pd.read_parquet(WS.P5 / "pairs.parquet")
    _, te = level_split(c.meta, seed)
    m = c.meta[te & (c.meta.kind == kind).to_numpy()]
    ids = sorted(m.pair_id.unique())
    ids = list(np.random.default_rng(seed).choice(ids, min(n, len(ids)), replace=False))
    hooks = ResidualHooks(s.backbone)
    res = []
    for pid in ids:
        i0 = m.index[(m.pair_id == pid) & (m.twin == 0)][0]
        i1 = m.index[(m.pair_id == pid) & (m.twin == 1)][0]
        r0 = items.iloc[i0]
        order = json.loads(r0.order) if isinstance(r0.order, str) else list(r0.order)
        idx = item_positions(s, r0.text, order, int(r0.focus_line))
        src = {p: torch.tensor(c.x(layer, p, [i1])[0]) for p in pos_names}

        def fn(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h.clone()
            for p in pos_names:
                h[0, idx[p]] = src[p].to(h.device, h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        hnd = hooks.layers[layer].register_forward_hook(fn)
        try:
            o = s.score([request(r0.text, order)], prefix_text=s.pt)[0]
        finally:
            hnd.remove()
        pp = np.zeros(11)
        for k_, v_ in zip(o["keys"], o["probs"]):
            pp[NAME_TO_ID[k_]] = v_
        r1 = items.iloc[i1]
        o0, o1 = s.score([request(r0.text, order), request(r1.text, json.loads(r1.order) if isinstance(r1.order, str)
                                                            else list(r1.order))], prefix_text=s.pt)
        p0, p1 = np.zeros(11), np.zeros(11)
        for o_, p_ in ((o0, p0), (o1, p1)):
            for k_, v_ in zip(o_["keys"], o_["probs"]):
                p_[NAME_TO_ID[k_]] = v_
        tv01, tv0p, tvp1 = 0.5 * np.abs(p0 - p1).sum(), 0.5 * np.abs(p0 - pp).sum(), 0.5 * np.abs(pp - p1).sum()
        res.append((tv01, tv0p, tvp1))
    r = np.array(res)
    big = r[:, 0] > 0.1
    return dict(kind=kind, layer=layer, positions=pos_names, n=len(r), mean_tv_twins=float(r[:, 0].mean()),
                mean_tv_twin0_patched=float(r[:, 1].mean()), mean_tv_patched_twin1=float(r[:, 2].mean()),
                frac_recovered=float(np.mean(1 - r[big, 2] / r[big, 0])) if big.any() else None, n_tv_gt_0p1=int(big.sum()),
                note="frac_recovered = 1 - TV(patched, twin1)/TV(twin0, twin1) over pairs with TV > 0.1; 1.0 = patched twin 0 "
                     "behaves exactly like twin 1. All three runs on the same GPU.")
