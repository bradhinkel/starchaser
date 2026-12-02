"""Option-span steering mask (model env: needs torch). A toy backbone, no model weights."""
import pytest

torch = pytest.importorskip("torch")
from interp.hooks import ResidualHooks  # noqa: E402

OPEN, CLOSE, D = 7, 8, 4


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(16, D)
        self.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

    def forward(self, input_ids=None):
        h = self.emb(input_ids)
        for m in self.layers:
            h = m(h)
        return h


def _run(ids, **kw):
    torch.manual_seed(0)
    net = Toy()
    base = net(input_ids=ids)
    v = torch.zeros(D)
    v[0] = 1.0
    with ResidualHooks(net).steer(1, v, **kw):
        out = net(input_ids=ids)
    return base, out


def test_span_mask_only_touches_option_tokens():
    # state 1 2, option [7 3 8], question 4, option [7 5 6 8], decide 9; second row padded with 0
    ids = torch.tensor([[1, 2, 7, 3, 8, 4, 7, 5, 6, 8, 9],
                        [7, 3, 8, 9, 0, 0, 0, 0, 0, 0, 0]])
    inside = torch.tensor([[0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0],
                           [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)
    base, out = _run(ids, mode="reflect", c=0.3, span=(OPEN, CLOSE))
    changed = (out - base).abs().sum(-1) > 1e-6
    assert torch.equal(changed, inside & (base[..., 0] - 0.3).abs().gt(1e-6))
    assert torch.allclose(out[inside][:, 0], 0.6 - base[inside][:, 0], atol=1e-6)
    assert torch.allclose(out[inside][:, 1:], base[inside][:, 1:])


def test_no_span_touches_everything_and_hooks_are_removed():
    ids = torch.tensor([[1, 2, 7, 3, 8, 9]])
    base, out = _run(ids, mode="scale", alpha=0.0, c=0.0)
    assert torch.allclose(out[..., 0], torch.zeros_like(out[..., 0]))
    net = Toy()
    with ResidualHooks(net).steer(1, torch.ones(D), mode="reflect", span=(OPEN, CLOSE)):
        pass
    assert not net._forward_pre_hooks and not net.layers[1]._forward_hooks
