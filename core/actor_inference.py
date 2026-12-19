"""Exact-width inference for a self-play actor's immutable checkpoint.

Only the actor and the matching sweep opt in. The caller still owns AMP
and the counters. The learner, general network factories and independent
FP32 evaluation keep their existing precision and batch semantics.
"""

from __future__ import annotations

from collections.abc import Sequence
from threading import Lock

import torch

from core.amp import AmpMode
from core.cuda_graph import SparseGraph
from core.game import Action, Game, State
from core.mcts import BatchEvaluator, Evaluator
from core.network import (
    Network,
    _frozen_bytes,
    _reject_cross_wiring,
    _validated_surface,
    make_batched_network_evaluator,
    make_network_evaluator,
)

_WIDTHS = frozenset((1, 2, 4, 8, 16, 32, 64))
_SPARSE_LIMIT = 1024
_Result = tuple[float, dict[Action, float]]


def _forward(net: Network, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the normal batched network, including its own value head."""
    return net(x)[:2]


def _read(graph: SparseGraph, planes: list[bytearray], legal: list[list[Action]]) -> list[_Result]:
    """Overwrite every byte and gather slot, then detach every returned value."""
    raw = memoryview(graph.pixels).cast("B")
    raw[:] = planes[0] if len(planes) == 1 else bytearray().join(planes)
    for i, ids in enumerate(legal):
        graph.ids[i, : len(ids)] = ids
        # Only the gather has spare columns. Never add a network row.
        graph.ids[i, len(ids) :] = ids[0]
    graph.launch()
    answers = graph.read()
    result = []
    for i, ids in enumerate(legal):
        values = answers[i, : len(ids) + 1].tolist()
        result.append((values[0], dict(zip(ids, values[1:], strict=True))))
    return result


def make_actor_evaluators(
    net: Network, game: Game, device: str
) -> tuple[Evaluator, BatchEvaluator]:
    """Build a scalar and a batched reader for one published version.

    The actor owns the CUDA process and keeps these weights in eval mode.
    A new version gets a new pair and new buffers. Unsupported calls take
    the entire original path, with no regrouping or precision changes.
    """
    scalar = make_network_evaluator(net, game, device=device)
    batch = make_batched_network_evaluator(net, game, device=device)
    amp = AmpMode.resolve(device)
    if amp.device_type != "cuda" or not amp.enabled:
        return scalar, batch

    surface = _validated_surface(net, game)
    capacity = min(_SPARSE_LIMIT, net.config.num_actions)
    graphs: dict[tuple[int, torch.dtype], SparseGraph] = {}
    lock = Lock()

    def evaluate(board: Game, states: Sequence[State], *, single: bool = False) -> list[_Result]:
        def eager() -> list[_Result]:
            return [scalar(board, states[0])] if single else batch(board, states)

        _reject_cross_wiring(game, surface, board)
        n = len(states)
        if n not in _WIDTHS or not amp.observed():
            return eager()
        if net.training:
            raise RuntimeError("actor weights must stay in eval mode")
        legal = [list(board.legal_moves(s)) for s in states]
        if any(not ids or len(ids) > capacity for ids in legal):
            return eager()
        if any(min(ids) < 0 or max(ids) >= net.config.num_actions for ids in legal):
            raise ValueError("legal ID outside the policy head")
        planes = []
        for state in states:
            pixels = _frozen_bytes(game, state)
            if pixels is None:
                return eager()
            planes.append(pixels)

        dtype = (
            torch.get_autocast_dtype("cuda")
            if hasattr(torch, "get_autocast_dtype")
            else torch.get_autocast_gpu_dtype()
        )
        key = n, dtype
        with lock, torch.inference_mode():
            # Return a slot to the cache only after a successful read. A
            # failure at any stage forces a new capture and parity check.
            graph = graphs.pop(key, None)
            first = graph is None
            if first:
                graph = SparseGraph(
                    net,
                    torch.device(device),
                    n,
                    capacity,
                    forward=_forward,
                    amp=True,
                    blocking=True,
                )
            result = _read(graph, planes, legal)
            if first and result != eager():
                raise RuntimeError("captured actor results disagree with eager autocast")
            graphs[key] = graph
            return result

    def one(board: Game, state: State) -> _Result:
        return evaluate(board, [state], single=True)[0]

    return one, evaluate
