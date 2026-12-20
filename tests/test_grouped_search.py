"""The grouped worker may postpone allocation, never evaluation or backup."""

import math
import struct

import pytest

from core import eval_search
from core.eval_inference import LeafCodec, ordered_reply, unpack_reply
from core.eval_run import _RemoteAgents
from core.eval_search import GroupedEvaluator, _MoveSearch
from core.mcts import MCTS
from core.runner import _OpeningRestricted
from games.blokus_duo import BlokusDuo
from games.blokus_duo.baselines import start_square_balancer
from games.blokus_duo.config import MICRO_CONFIG
from games.othello import Othello


def reply(game, packet):
    """Supply different logits for each legal index in its original order."""
    element_size = 1 if packet[4] == 1 else 4
    offset = 5 + element_size * game.input_planes * math.prod(game.input_shape)
    actions = memoryview(packet)[offset:].cast("i")
    assert actions
    value = (actions[0] % 17 - 8) / 8
    scores = [(i % 11 - 5) * 0.125 for i in actions]
    return struct.pack(f"={len(actions) + 1}f", value, *scores)


@pytest.mark.parametrize("form", [6, 7])
def test_worker_sends_each_leaf_in_the_order_already_obtained_by_search(monkeypatch, form):
    game = BlokusDuo()
    state = game.initial_state()
    codec = LeafCodec(game)
    legal_moves = game.legal_moves
    packets = []
    calls = []

    def legal(position):
        calls.append(position)
        return legal_moves(position)

    def exchange(packet):
        packets.append(packet)
        return reply(game, packet)

    monkeypatch.setattr(game, "legal_moves", legal)
    worker = _RemoteAgents(codec, exchange, 64).candidate_factory(3, form)(4096)
    chosen = worker.select_action(game, state)
    assert len(calls) == len(packets) == 64
    assert chosen in legal_moves(state)
    monkeypatch.setattr(game, "legal_moves", legal_moves)
    for position, packet in zip(calls, packets, strict=True):
        assert codec.pack(3, game, position)[1] == packet


def search_position(kind):
    if kind == "pass":
        game = Othello()
        state = game.initial_state()
        while game.legal_moves(state) != [64]:
            state = game.apply(state, game.legal_moves(state)[0])
        return game, game, state
    game = BlokusDuo(config=MICRO_CONFIG if kind == "micro" else None)
    state = game.initial_state()
    if kind == "opening":
        first = game.legal_moves(state)[0]
        return game, _OpeningRestricted(game, start_square_balancer(game, first)), state
    return game, game, state


def assert_same_tree(expected, actual):
    """Force every unused policy and compare the full sparse tree."""
    assert actual.completed_simulations == expected.completed_simulations
    assert actual.best_action() == expected.best_action()
    stack = [(expected.root, actual.root)]
    while stack:
        left, right = stack.pop()
        if right in actual._pending:
            assert right.is_expanded and not right.N and not right.children
            actual._materialize(right)
        assert left.state == right.state
        assert (left.to_play, left.is_terminal) == (right.to_play, right.is_terminal)
        assert left.is_expanded == right.is_expanded
        assert not left.in_flight and not right.in_flight
        for field in ("actions", "P", "N", "Q", "W", "vloss"):
            assert getattr(left, field) == getattr(right, field)
        for a, b in zip(left.children, right.children, strict=True):
            assert (a is None) == (b is None)
            if a is not None:
                stack.append((a, b))
    assert not actual._pending


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("kind", ["opening", "micro", "pass"])
def test_fresh_search_matches_ordinary_requests_and_all_edges(kind, uniform):
    board, game, state = search_position(kind)
    codec = LeafCodec(board)
    sent = []
    expected = []

    def ordinary(owner, position):
        legal, raw = codec.pack(2, owner, position)
        expected.append(raw)
        return unpack_reply(legal, reply(board, raw))

    def exchange(raw):
        sent.append(raw)
        return reply(board, raw)

    other = MCTS(game, evaluate=ordinary, uniform_prior=uniform)
    worker = _MoveSearch(game, GroupedEvaluator(codec, exchange, 2), uniform)
    other.run(512, root_state=state)
    worker.run(512, root_state=state)
    assert sent == expected
    assert worker._pending and worker.root not in worker._pending
    assert sum(worker.root.N) == 511
    assert_same_tree(other, worker)


@pytest.mark.parametrize("form", [5, 6, 7])
def test_worker_obeys_opening_and_restarts_each_move(form):
    game, view, state = search_position("opening")
    codec = LeafCodec(game)
    packets = []

    def exchange(packet):
        packets.append(packet)
        return reply(game, packet)

    player = _RemoteAgents(codec, exchange, 64).candidate_factory(3, form)(1)
    a = player.select_action(view, state)
    first = packets.copy()
    packets.clear()
    assert player.select_action(view, state) == a
    assert a in view.legal_moves(state)
    assert first == packets
    assert len(first) == (1 if form == 5 else 64)
    assert first[0] == codec.pack(3, view, state)[1]
    assert first[0] != codec.pack(3, game, state)[1]


@pytest.mark.parametrize("width", [1, 64, 65, 828, 1065])
def test_policy_scan_handles_extremes_and_nonfinite_bits_in_the_last_slot(width):
    # Keep the FP32 payloads intact, including a signaling NaN.
    regular = [0x7F7FFFFF, 0xFF7FFFFF, 1, 0x80000000]
    prefix = (regular * width)[: width - 1]
    for bits in (*regular, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001):
        packet = struct.pack(f"=f{width}I", 0.5, *prefix, bits)
        _, logits = ordered_reply(range(width), packet)
        assert eval_search._finite_policy(logits) is (bits in regular)
        assert logits.tobytes() == packet[4:]


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("short", "wrong number"),
        ("long", "wrong number"),
        ("bad value", "leaf value"),
        ("nan", "priors must be finite"),
        ("inf", "priors must be finite"),
        ("nan last", "priors must be finite"),
        ("inf last", "priors must be finite"),
        ("all masked", "priors must be finite"),
    ],
)
def test_invalid_unvisited_leaf_rolls_back_before_backup(problem, message):
    board = BlokusDuo()
    calls = 0

    def exchange(packet):
        nonlocal calls
        calls += 1
        raw = reply(board, packet)
        if calls != 2:
            return raw
        if problem == "short":
            return raw[:-1]
        if problem == "long":
            return raw + bytes(4)
        if problem == "bad value":
            return struct.pack("=f", 1.5) + raw[4:]
        if problem == "all masked":
            return raw[:4] + struct.pack("=f", -math.inf) * (len(raw) // 4 - 1)
        if problem.endswith(" last"):
            assert len(raw) // 4 - 1 > 64
            return raw[:-4] + struct.pack("=f", float(problem.split()[0]))
        return raw[:4] + struct.pack("=f", float(problem)) + raw[8:]

    worker = _MoveSearch(board, GroupedEvaluator(LeafCodec(board), exchange, 3), False)
    with pytest.raises(ValueError, match=message):
        worker.run(2, root_state=board.initial_state())
    assert calls == 2 and worker.completed_simulations == 1
    assert not any(worker.root.N) and not any(worker.root.vloss)
    assert not worker._pending
    child = next(c for c in worker.root.children if c is not None)
    assert not child.in_flight and not child.is_expanded and not child.actions


def test_grouped_priors_follow_the_reply_without_rebuilding_an_action_map(monkeypatch):
    game = BlokusDuo(config=MICRO_CONFIG)
    state = game.initial_state()
    codec = LeafCodec(game)
    actions, request = codec.pack(1, game, state)
    packet = reply(game, request)
    _, raw = unpack_reply(actions, packet)
    expected = MCTS(game)._priors(actions, raw)

    def unexpected(*args):
        pytest.fail("grouped logits already follow the legal action order")

    tree = _MoveSearch(game, GroupedEvaluator(codec, lambda _: packet, 1), False)
    monkeypatch.setattr(tree, "_priors", unexpected)
    root = tree.run(1, root_state=state)
    assert root.actions == actions
    assert root.P == expected


@pytest.mark.parametrize("index", [0, -1])
def test_mixed_negative_infinity_remains_a_valid_mask(index):
    board = BlokusDuo()

    def exchange(packet):
        raw = reply(board, packet)
        assert len(raw) // 4 - 1 > 64
        if index == -1:
            return raw[:-4] + struct.pack("=f", -math.inf)
        return raw[:4] + struct.pack("=f", -math.inf) + raw[8:]

    worker = _MoveSearch(board, GroupedEvaluator(LeafCodec(board), exchange, 3), False)
    worker.run(2, root_state=board.initial_state())
    leaf = next(c for c in worker.root.children if c is not None)
    assert leaf not in worker._pending
    assert leaf.P[index] == 0 and sum(leaf.P) == pytest.approx(1)
    assert sum(worker.root.N) == 1


def test_an_unvisited_policy_survives_a_reused_reply_buffer():
    game = BlokusDuo()
    replies = []

    def exchange(packet):
        raw = bytearray(reply(game, packet))
        replies.append(raw)
        return raw

    tree = _MoveSearch(game, GroupedEvaluator(LeafCodec(game), exchange, 1), False)
    tree.run(2, root_state=game.initial_state())
    (node,) = tree._pending
    _, logits = unpack_reply(node.actions, replies[1])
    replies[1][:] = bytes(len(replies[1]))
    tree._materialize(node)
    assert node.P == tree._priors(node.actions, logits)
    assert len(set(node.P)) > 1


def test_terminal_search_makes_no_inference_request():
    game = Othello()
    state = game.initial_state()
    while not game.is_terminal(state):
        state = game.apply(state, game.legal_moves(state)[0])

    def unexpected(packet):
        pytest.fail("terminal leaf sent to evaluator")

    tree = _MoveSearch(game, GroupedEvaluator(LeafCodec(game), unexpected, 1), False)
    tree.run(3, root_state=state)
    assert tree.completed_simulations == 3
    assert not tree._pending
