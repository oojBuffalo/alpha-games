"""Evaluate a single move in a grouped worker, preserving serial search order."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from core.eval_inference import LeafCodec, ordered_reply, unpack_reply
from core.game import Action, Game, State
from core.mcts import MCTS, _Node


def _finite_policy(scores: memoryview) -> bool:
    """Check the FP32 view directly, avoiding array setup for short policies."""
    if len(scores) <= 64:
        return all(map(math.isfinite, scores))
    return bool(np.isfinite(scores).all())


@dataclass(frozen=True)
class GroupedEvaluator:
    """One channel to one frozen member. The parent evaluates every request."""

    codec: LeafCodec
    exchange: Callable[[bytes], bytes]
    version: int

    def __call__(self, game: Game, state: State) -> tuple[float, dict[Action, float]]:
        """Retain the ordinary evaluator interface for policy-only play."""
        actions, packet = self.codec.pack(self.version, game, state)
        return unpack_reply(actions, self.exchange(packet))

    def search(self, game: Game, state: State, sims: int, uniform_prior: bool) -> Action:
        """Discard this tree and all its pending policies after choosing a move."""
        tree = _MoveSearch(game, self, uniform_prior)
        tree.run(sims, root_state=state)
        return tree.best_action()


class _MoveSearch(MCTS):
    """Wait to allocate a leaf's edges until the search actually visits one.

    A single serial search needs every leaf value immediately. It only
    uses the leaf's priors and child statistics on a subsequent descent.
    The root is also inspected to choose the move, so always fill it.
    """

    def __init__(self, game: Game, remote: GroupedEvaluator, uniform_prior: bool):
        super().__init__(game, evaluate=remote, uniform_prior=uniform_prior, root_noise=None)
        self._remote = remote
        self._pending: dict[_Node, memoryview | None] = {}

    def _policy(self, node: _Node, logits: memoryview | None) -> list[float]:
        if logits is None:
            return self._priors(node.actions, None)
        # ordered_reply checked the length against this exact legal list.
        return self._normalize_logits(list(logits))

    def _evaluate_leaves(self, leaves: Sequence[_Node]) -> list[tuple[float, list[float]]]:
        if not leaves:  # A terminal leaf requires no network call.
            return []
        (node,) = leaves  # One outstanding leaf per independent search.
        remote = self._remote
        _, packet = remote.codec.pack(remote.version, self.game, node.state, legal=node.actions)
        value, logits = ordered_reply(node.actions, remote.exchange(packet))
        value = self._checked(value)
        scores = None if self.uniform_prior else logits
        # A finite FP32 vector always normalizes. Send infinities and NaNs
        # through the original check now, including legal mixed -inf masks.
        if node is self.root or (scores is not None and not _finite_policy(scores)):
            return [(value, self._policy(node, scores))]
        self._pending[node] = scores
        return [(value, [])]

    def _fill_expand(self, node: _Node, value: float, priors: list[float]) -> float:
        if node in self._pending:
            # A later descent must select an edge here, never evaluate this leaf twice.
            node.is_expanded = True
            return value
        return super()._fill_expand(node, value, priors)

    def _materialize(self, node: _Node) -> None:
        scores = self._pending.pop(node)
        # This call only installs statistics. The original value was already backed up.
        super()._fill_expand(node, 0.0, self._policy(node, scores))

    def _select_edge(self, node: _Node) -> int:
        if node in self._pending:
            self._materialize(node)
        return super()._select_edge(node)
