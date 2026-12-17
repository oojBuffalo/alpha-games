"""Resource and precision checks for the grouped evaluation workers."""

import gc

import pytest
import torch

from core import eval_dispatch as dispatch
from core.eval_inference import _independent_forward


@pytest.mark.parametrize("start", [0, 700, 100000])
def test_grouped_gc_is_scoped_to_worker_lifetime(monkeypatch, start):
    seen = []
    before = gc.get_threshold()
    usual = (start, 17, 19)
    monkeypatch.setattr(dispatch.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(dispatch.torch, "get_num_threads", lambda: 1)
    monkeypatch.setattr(dispatch, "_lane", lambda *args: seen.append(gc.get_threshold()))
    try:
        gc.set_threshold(*usual)
        dispatch._worker([object(), object()], None, 1)
        assert gc.get_threshold() == usual
        threshold = max(start, 80_000) if start else 0
        assert seen == [(threshold, 17, 19)] * 2

        def fail(_):
            raise RuntimeError("cannot start worker thread")

        monkeypatch.setattr(dispatch.threading.Thread, "start", fail)
        with pytest.raises(RuntimeError, match="cannot start"):
            dispatch._worker([object()], None, 1)
        assert gc.get_threshold() == usual
    finally:
        gc.set_threshold(*before)


@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_forward_uses_only_checked_layer_widths(width):
    # Index each row. A changed concatenation order breaks the policy and value checks.
    calls = []

    def layer(name):
        def record(inputs):
            calls.append((name, len(inputs)))
            return inputs

        return record

    class Network:
        def __call__(self, inputs):
            calls.append(("single", len(inputs)))
            return inputs, torch.tanh(inputs.flatten()), None

    net = Network()
    for name in ("stem", "blocks", "policy_logits", "value_conv", "value_fc"):
        setattr(net, name, layer(name))
    x = torch.arange(width, dtype=torch.float32).view(width, 1)
    p, v = _independent_forward(net, x)
    assert torch.equal(p, x)
    assert torch.equal(v, torch.tanh(x.flatten()))
    if width == 1:
        assert calls == [("single", 1)]
    else:
        assert calls == (
            [("stem", min(4, width))] * (2 if width == 8 else 1)
            + [("blocks", width), ("policy_logits", width)]
            + [("value_conv", 1)] * width
            + [("value_fc", width)]
        )
