"""Exact serial PUCT decisions for large sets of unvisited moves."""

import math
import random

import pytest

from core.mcts import MCTS, _SerialOrder
from tests.fixtures.pass_game import PassGame, Scenario


def _wide_game(width=48):
    # Action order is reversed and sparse. Internal states alternate
    # between a skipped turn and a normal player change.
    actions = list(range(3 * width, 0, -3))
    first = {a: i for i, a in enumerate(actions, start=1)}
    leaves = {a: i for i, a in enumerate(actions, start=1 + width)}
    return PassGame(
        Scenario(
            start=0,
            to_play={0: 0, **{i: i % 2 for i in first.values()}},
            edges={0: list(first.items()), **{i: list(leaves.items()) for i in first.values()}},
            terminal={i: (0.0, 0.0) for i in leaves.values()},
        )
    )


def _full_choice(tree, node):
    assert not any(node.vloss)
    total = sum(node.N)
    c = tree.c_init + math.log((total + tree.c_base + 1.0) / tree.c_base)
    scores = [
        (w / n if n else 0.0) + c * p * math.sqrt(total) / (1.0 + n)
        for w, n, p in zip(node.W, node.N, node.P, strict=True)
    ]
    return scores.index(max(scores))


@pytest.mark.parametrize("width", [32, 65, 828])
@pytest.mark.parametrize("uniform", [True, False])
def test_wide_search_matches_independent_full_scan_on_every_edge(monkeypatch, width, uniform):
    board = _wide_game(width)

    def evaluator(game, state):
        rng = random.Random(state)
        return (state % 13 - 6) / 8, {
            a: rng.choice([-1000.0, 0.0, -0.1, -0.2, rng.random()]) for a in game.legal_moves(state)
        }

    tree = MCTS(board, evaluate=evaluator, uniform_prior=uniform)
    calls = []
    select, ranked = tree._select_edge, _SerialOrder.select

    def counted(order, node, c, sqrt_total):
        assert order.total == sum(node.N)
        assert sqrt_total == math.sqrt(order.total)
        calls.append(order.total)
        return ranked(order, node, c, sqrt_total)

    def checked(node):
        choice = select(node)
        assert choice == _full_choice(tree, node)
        return choice

    monkeypatch.setattr(_SerialOrder, "select", counted)
    monkeypatch.setattr(tree, "_select_edge", checked)
    root = tree.run(512, board.initial_state())
    assert calls and sum(root.N) == 511
    assert tree.completed_simulations == 512
    assert tree._serial_order is None


def test_serial_count_follows_each_backup_even_on_revisited_edges(monkeypatch):
    game = _wide_game(32)
    tree = MCTS(game, evaluate=lambda *_: (0.0, None))
    backup = tree._backup
    updates = []

    def check(path, ref_player, leaf_value):
        backup(path, ref_player, leaf_value)
        for node, i in path:
            assert not any(node.vloss)
            index = tree._serial_order.get(node)
            if index is not None:
                assert index.total == sum(node.N)
                assert sorted(index.visited) == [k for k, n in enumerate(node.N) if n]
                updates.append((node is tree.root, node.N[i]))

    monkeypatch.setattr(tree, "_backup", check)
    tree.run(512, game.initial_state())
    assert any(is_root and visits > 1 for is_root, visits in updates)
    assert any(not is_root for is_root, visits in updates)
    assert tree._serial_order is None


def test_different_priors_that_round_to_a_tie_choose_the_lower_action_id():
    board = _wide_game()
    tree = MCTS(board, evaluate=lambda *_: (0.0, None))
    node = tree.run(1, board.initial_state())
    small = 7 / 1024
    larger = math.nextafter(small, 1.0)
    c = tree.c_init + math.log((tree.c_base + 2.0) / tree.c_base)
    assert small < larger and c * small == c * larger
    # Already visited the lowest action. Its negative Q leaves an exact
    # score tie among two unvisited edges with unequal priors.
    node.N[0] = 1
    node.Q[0] = node.W[0] = -1.0
    node.P = [1.0 - small - larger, small, larger] + [0.0] * (len(node.N) - 3)
    assert _SerialOrder(node).select(node, c, 1.0) == _full_choice(tree, node) == 1


def test_exhausted_order_and_equal_visited_scores_use_the_first_edge():
    game = _wide_game(32)
    tree = MCTS(game, evaluate=lambda *_: (0.0, None))
    root = tree.run(65, game.initial_state())
    assert root.N == [2] * 32
    assert _SerialOrder(root).select(root, 1.25, 8.0) == 0
    assert tree.best_action() == 3


def test_failed_evaluation_drops_the_index_before_retry():
    game = _wide_game()
    calls = 0

    def fail_once(*_):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise ArithmeticError
        return 0.0, None

    tree = MCTS(game, evaluate=fail_once)
    with pytest.raises(ArithmeticError):
        tree.run(512, game.initial_state())
    assert tree._serial_order is None
    assert tree.completed_simulations == 2
    tree.run(510)
    reference = MCTS(game, evaluate=lambda *_: (0.0, None))
    reference.run(512, game.initial_state())
    assert tree.action_visit_counts() == reference.action_visit_counts()
    assert tree.action_values() == reference.action_values()


def test_ineligible_searches_do_not_use_prior_order(monkeypatch):
    def forbidden(*args):
        pytest.fail("unexpected serial index")

    monkeypatch.setattr(_SerialOrder, "select", forbidden)
    game = _wide_game()

    def evaluate(*_):
        return 0.0, None

    MCTS(game, evaluate=evaluate).run(64, 0, batch_size=2)
    MCTS(game, evaluate_batch=lambda g, states: [evaluate()] * len(states)).run(64, 0)
    MCTS(game, evaluate=evaluate, root_noise=(0.25, 10.8, random.Random(1))).run(64, 0)
    MCTS(_wide_game(31), evaluate=evaluate).run(64, 0)
    tree = MCTS(game, evaluate=evaluate)
    tree.set_root(0)
    tree.run(64)
