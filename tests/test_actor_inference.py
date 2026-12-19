"""A private CUDA actor must see exactly the observations requested by search."""

from dataclasses import replace

import pytest
import torch

from core import actor_inference as actors
from core.amp import AmpMode
from core.network import (
    Network,
    NetworkConfig,
    make_batched_network_evaluator,
    make_network_evaluator,
)
from core.runner import _OpeningRestricted
from games.blokus_duo import BlokusDuo
from games.blokus_duo.baselines import start_square_balancer
from games.blokus_duo.config import MICRO_CONFIG
from games.othello import Othello


def small_net(game):
    config = replace(NetworkConfig.from_game(game), trunk_channels=8, trunk_blocks=1)
    return Network(config).eval()


def test_cpu_keeps_the_original_actor_pair(monkeypatch):
    game = BlokusDuo(config=MICRO_CONFIG)
    state = game.initial_state()
    net = small_net(game)
    monkeypatch.setattr(game, "encode_state_bytes", lambda state: pytest.fail("unexpected packing"))
    one, batch = actors.make_actor_evaluators(net, game, "cpu")
    assert one(game, state) == make_network_evaluator(net, game)(game, state)
    assert batch(game, [state] * 2) == make_batched_network_evaluator(net, game)(game, [state] * 2)
    assert batch(game, []) == []


def simulate_capture(monkeypatch, *, corrupt=False):
    """Run the buffer and cache logic without CUDA. Replace only device operations."""
    starts, calls = [], []
    monkeypatch.setattr(
        actors,
        "make_network_evaluator",
        lambda net, game, device: make_network_evaluator(net, game),
    )
    monkeypatch.setattr(
        actors,
        "make_batched_network_evaluator",
        lambda net, game, device: make_batched_network_evaluator(net, game),
    )
    monkeypatch.setattr(AmpMode, "observed", lambda self: True)

    class OnHost:
        def __init__(self, net, device, width, capacity, **kwargs):
            starts.append((net, width, capacity))
            self.net = net
            cfg = net.config
            self.x = torch.zeros((width, cfg.input_planes, *cfg.input_shape), dtype=torch.uint8)
            self.pixels = self.x.view(width, -1).numpy()
            self.ids = torch.zeros((width, capacity), dtype=torch.int32).numpy()

        def launch(self):
            calls.append((self.net, self.x.clone(), self.ids.copy()))

        @torch.inference_mode()
        def read(self):
            policy, value, _ = self.net(self.x.float())
            indices = torch.from_numpy(self.ids).long()
            if corrupt:
                value = value + 1
            return torch.cat((value[:, None], policy.gather(1, indices)), 1).numpy()

    monkeypatch.setattr(actors, "SparseGraph", OnHost)
    return starts, calls


def test_exact_width_and_order_across_reuse_restriction_and_publication(monkeypatch):
    starts, calls = simulate_capture(monkeypatch)
    game = BlokusDuo(config=MICRO_CONFIG)
    s = game.initial_state()
    first = game.legal_moves(s)[0]
    t = game.apply(s, first)
    view = _OpeningRestricted(game, start_square_balancer(game, first))
    net, successor = small_net(game), small_net(game)
    one, batch = actors.make_actor_evaluators(net, game, "cuda")
    single = make_network_evaluator(net, game)
    eager = make_batched_network_evaluator(net, game)
    assert one(view, s) == single(view, s)
    assert batch(game, [t]) == [single(game, t)]
    for states in ([s, t], [t, t], [t, s], [s] * 4):
        result = batch(game, states)
        assert result == eager(game, states)
        assert [list(row) for _, row in result] == [list(game.legal_moves(q)) for q in states]
    newer, _ = actors.make_actor_evaluators(successor, game, "cuda")
    assert newer(game, s) == make_network_evaluator(successor, game)(game, s)
    assert one(game, s) == single(game, s)
    assert [(n, w) for n, w, _ in starts] == [(net, 1), (net, 2), (net, 4), (successor, 1)]
    assert [len(x) for _, x, _ in calls] == [1, 1, 2, 2, 2, 4, 1, 1]
    legal = list(view.legal_moves(s))
    assert len(legal) < len(game.legal_moves(s))
    assert calls[0][2][0].tolist() == legal + [legal[0]] * (net.config.num_actions - len(legal))
    assert calls[1][1][0].tolist() == torch.tensor(game.encode_state(t)).tolist()


def test_eager_fallback_keeps_whole_batch_and_precision(monkeypatch):
    starts, calls = simulate_capture(monkeypatch)
    game = BlokusDuo(config=MICRO_CONFIG)
    net = small_net(game)
    s = game.initial_state()
    eager = make_batched_network_evaluator(net, game)
    one, batch = actors.make_actor_evaluators(net, game, "cuda")
    assert batch(game, []) == []
    for n in (3, 63, 65, 128):
        assert batch(game, [s] * n) == eager(game, [s] * n)
    with monkeypatch.context() as context:
        context.setattr(AmpMode, "observed", lambda self: False)
        assert one(game, s) == make_network_evaluator(net, game)(game, s)
        assert batch(game, [s]) == eager(game, [s])
    t = game.apply(s, game.legal_moves(s)[0])
    encode = game.encode_state_bytes
    with monkeypatch.context() as context:
        context.setattr(game, "encode_state_bytes", lambda q: encode(q) if q == s else None)
        assert batch(game, [s, t]) == eager(game, [s, t])
    with monkeypatch.context() as context:
        context.setattr(game, "legal_moves", lambda q: [])
        assert batch(game, [s]) == eager(game, [s])
    assert not starts and not calls


def test_legal_capacity_is_inclusive_and_never_truncates(monkeypatch):
    starts, _ = simulate_capture(monkeypatch)
    game = BlokusDuo(config=MICRO_CONFIG)
    s = game.initial_state()
    ids = game.legal_moves(s)
    net = small_net(game)
    eager = make_network_evaluator(net, game)
    for limit in (len(ids) - 1, len(ids)):
        monkeypatch.setattr(actors, "_SPARSE_LIMIT", limit)
        one, _ = actors.make_actor_evaluators(net, game, "cuda")
        assert one(game, s) == eager(game, s)
    assert starts == [(net, 1, len(ids))]


def test_rejects_bad_surface_legal_ids_and_encoded_shape_before_capture(monkeypatch):
    starts, _ = simulate_capture(monkeypatch)
    game = BlokusDuo(config=MICRO_CONFIG)
    s = game.initial_state()
    net = small_net(game)
    one, batch = actors.make_actor_evaluators(net, game, "cuda")
    with pytest.raises(ValueError, match="does not match"):
        actors.make_actor_evaluators(net, Othello(), "cuda")
    with pytest.raises(ValueError, match="cross-wired"):
        batch(Othello(), [])
    for invalid in (-1, net.config.num_actions, 2**32):
        monkeypatch.setattr(game, "legal_moves", lambda q, a=invalid: [a])
        with pytest.raises(ValueError, match="legal ID"):
            one(game, s)
    monkeypatch.setattr(game, "legal_moves", lambda q: [1])
    monkeypatch.setattr(game, "encode_state_bytes", lambda q: bytearray(1))
    with pytest.raises(ValueError, match="expected encoded"):
        one(game, s)
    assert not starts


def test_an_existing_graph_never_overrides_a_new_precision_or_training_mode(monkeypatch):
    starts, calls = simulate_capture(monkeypatch)
    game = BlokusDuo(config=MICRO_CONFIG)
    net = small_net(game)
    s = game.initial_state()
    one, _ = actors.make_actor_evaluators(net, game, "cuda")
    precision = torch.float16
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda device: precision, raising=False)
    one(game, s)
    precision = torch.bfloat16
    one(game, s)
    precision = torch.float16
    one(game, s)
    net.train()
    with pytest.raises(RuntimeError, match="eval mode"):
        one(game, s)
    assert len(starts) == 2 and len(calls) == 3


def test_failed_first_replay_is_never_cached(monkeypatch):
    starts, _ = simulate_capture(monkeypatch, corrupt=True)
    game = BlokusDuo(config=MICRO_CONFIG)
    _, batch = actors.make_actor_evaluators(small_net(game), game, "cuda")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="disagree"):
            batch(game, [game.initial_state()] * 2)
    assert len(starts) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_cuda_actor_matches_eager_autocast_for_every_supported_width_and_reuse():
    game = BlokusDuo()
    net = Network(NetworkConfig.from_game(game))
    one, batch = actors.make_actor_evaluators(net, game, "cuda")
    single = make_network_evaluator(net, game, "cuda")
    eager = make_batched_network_evaluator(net, game, "cuda")
    s = game.initial_state()
    t = game.apply(s, game.legal_moves(s)[0])
    with AmpMode.resolve("cuda").autocast():
        assert one(game, s) == single(game, s)
        for width in (1, 2, 4, 8, 16, 32, 64, 7):
            for states in ([t, s] * width, [s, t] * width):
                assert batch(game, states[:width]) == eager(game, states[:width])
    assert one(game, t) == single(game, t)
    assert batch(game, [s, t]) == eager(game, [s, t])


@pytest.mark.parametrize("failure", ["submit", "record", "synchronize"])
def test_failed_transfer_drains_before_releasing_pinned_memory(monkeypatch, failure):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from core.cuda_graph import SparseGraph

    device = torch.device("cuda:1")
    drained = []
    graph = SparseGraph.__new__(SparseGraph)
    graph.input = SimpleNamespace(device=device)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", drained.append)

    def step(name):
        if failure == name:
            raise RuntimeError(name)

    graph.graph = SimpleNamespace(replay=lambda: step("submit"))
    graph.done = SimpleNamespace(
        record=lambda: step("record"), synchronize=lambda: step("synchronize")
    )
    with pytest.raises(RuntimeError, match=failure):
        graph.launch()
        graph.read()
    assert drained == [device]


def test_failed_cached_read_is_never_retried_on_the_same_graph(monkeypatch):
    starts, calls = simulate_capture(monkeypatch)
    game = BlokusDuo(config=MICRO_CONFIG)
    one, _ = actors.make_actor_evaluators(small_net(game), game, "cuda")
    state = game.initial_state()
    expected = one(game, state)
    with monkeypatch.context() as patch:

        def fail(self):
            raise RuntimeError("interrupted")

        patch.setattr(actors.SparseGraph, "read", fail)
        with pytest.raises(RuntimeError, match="interrupted"):
            one(game, state)
    assert one(game, state) == expected
    assert len(starts) == 2 and len(calls) == 3
