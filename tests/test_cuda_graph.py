"""Lifetime of the immutable weights used by a captured CUDA forward."""

import gc
import weakref
from dataclasses import replace

import pytest
import torch

from core.actor_inference import _forward
from core.cuda_graph import SparseGraph
from core.eval_inference import _independent_forward
from core.network import Network, NetworkConfig
from games.blokus_duo import BlokusDuo
from games.blokus_duo.config import MICRO_CONFIG


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
@pytest.mark.parametrize("amp", [False, True])
def test_two_slots_keep_their_checkpoint_alive_until_the_last_slot_is_gone(amp):
    config = NetworkConfig.from_game(BlokusDuo(config=MICRO_CONFIG))
    config = replace(config, trunk_channels=8, trunk_blocks=1)
    net = Network(config).cuda().eval()
    model = weakref.ref(net)

    def capture(network):
        return SparseGraph(
            network,
            torch.device("cuda"),
            width=2,
            capacity=4,
            forward=_forward if amp else _independent_forward,
            amp=amp,
            blocking=amp,
        )

    first = capture(net)
    second = capture(net)
    second.ids[:] = [[2, 1, 0, 3], [3, 0, 1, 2]]
    second.pixels[1, ::2] = 1
    second.launch()
    expected = second.read().tobytes()

    del first, net
    gc.collect()
    # Check the lifetime before replay so a failure never dereferences released storage.
    assert model() is not None
    other = Network(config).cuda().eval()
    assert model() is not other
    second.launch()
    assert second.read().tobytes() == expected

    del second
    gc.collect()
    assert model() is None
