"""CPU checks of the weight-space algebra in edit/wsp.py (no model needed)."""
import pytest

torch = pytest.importorskip("torch")

from edit.wsp import fold_in, scale_out  # noqa: E402


def rmsnorm(x, g, eps=1e-6):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * (1 + g)


def test_reflection_reader_invariance():
    torch.manual_seed(0)
    d, k = 64, 48
    W, g, x = torch.randn(k, d, dtype=torch.float64), 0.3 * torch.randn(d, dtype=torch.float64), torch.randn(5, d, dtype=torch.float64)
    v = torch.randn(d, dtype=torch.float64); v /= v.norm()
    R = torch.eye(d, dtype=torch.float64) - 2 * torch.outer(v, v)
    Wf = fold_in(W, g, v, -1.0)
    assert torch.allclose(rmsnorm(x @ R.T, g) @ Wf.T, rmsnorm(x, g) @ W.T, atol=1e-10)


def test_scale_out_writer_and_embedding():
    torch.manual_seed(1)
    d = 32
    v = torch.randn(d, dtype=torch.float64); v /= v.norm()
    W = torch.randn(d, 20, dtype=torch.float64)       # writer: out = W @ a
    E = torch.randn(10, d, dtype=torch.float64)       # embedding rows
    for s in (-1.0, 0.0, 2.0):
        M = torch.eye(d, dtype=torch.float64) + (s - 1) * torch.outer(v, v)
        assert torch.allclose(scale_out(W, v, s), M @ W, atol=1e-12)
        assert torch.allclose(scale_out(E, v, s, is_embedding=True), E @ M.T, atol=1e-12)
    # reflection is an involution
    assert torch.allclose(scale_out(scale_out(W, v, -1.0), v, -1.0), W, atol=1e-12)


def test_fold_in_dead_channels_exact_when_v_is_live():
    """Gains with 1+g == 0 (Qwen3.5-9B layers 0-3): finite, and exact when v is zero on the dead channels."""
    torch.manual_seed(2)
    d, k = 64, 48
    W, x = torch.randn(k, d, dtype=torch.float64), torch.randn(5, d, dtype=torch.float64)
    g = 0.3 * torch.randn(d, dtype=torch.float64); g[[3, 17]] = -1.0
    v = torch.randn(d, dtype=torch.float64); v[[3, 17]] = 0.0; v /= v.norm()
    R = torch.eye(d, dtype=torch.float64) - 2 * torch.outer(v, v)
    Wf = fold_in(W, g, v, -1.0)
    assert torch.isfinite(Wf).all()
    assert torch.allclose(rmsnorm(x @ R.T, g) @ Wf.T, rmsnorm(x, g) @ W.T, atol=1e-10)


def test_scale_stream_minus_one_is_reflect_stream():
    from edit.wsp import Layout, reflect_stream, scale_stream
    torch.manual_seed(0)
    d, L = 16, 1
    lay = Layout(prefix="", n_layers=2, full_attn={1}, d_model=d)
    P = {lay.emb: torch.randn(50, d)}
    for l in range(2):
        for n in lay.layer_mats(l)["writers"]:
            P[n] = torch.randn(d, 8)
        for nrm, rs in lay.layer_mats(l)["readers"].items():
            P[nrm] = 0.1 * torch.randn(d)
            for r in rs:
                P[r] = torch.randn(8, d)
    v = torch.randn(d)
    v = v / v.norm()
    a = reflect_stream(P, lay, v, L, c=0.7)
    b = scale_stream(P, lay, v, L, c=-1.0, mu=0.7)
    assert a.keys() == b.keys()
    assert all(torch.allclose(a[k], b[k]) for k in a)
    nf = scale_stream(P, lay, v, L, c=0.0, mu=0.7, fold=False)   # c = 0: writers only, bias mu v
    assert not any("proj.weight" in k and ("q_proj" in k or "gate_proj" in k) for k in nf)
    assert torch.allclose(nf[lay.down_bias(L)], 0.7 * v)
