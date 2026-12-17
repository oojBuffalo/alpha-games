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


def test_grouped_setup_builds_the_index_once_but_keeps_private_positions(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from functools import lru_cache

    from core import eval_run
    from games.blokus_duo import EVAL_PROFILE, BlokusDuo, bitboard
    from games.blokus_duo.config import MICRO_CONFIG

    builds = []
    build = bitboard._rollout_tables.__wrapped__

    @lru_cache(maxsize=1)
    def count(config):
        builds.append(config)
        return build(config)

    monkeypatch.setattr(bitboard, "_rollout_tables", count)
    games = [BlokusDuo(config=MICRO_CONFIG) for _ in range(4)]
    control = BlokusDuo(config=MICRO_CONFIG)

    def fake_player(*args):
        return lambda cell, version, index: (cell, version, index)

    monkeypatch.setattr(eval_run, "_pair_player", fake_player)

    def prepare(game):
        play = eval_run._grouped_player(lambda: (game, EVAL_PROFILE), 1, 4, None)
        assert game._engine._recent is None
        assert play("cell", 1, 2) == ("cell", 1, 2)
        assert play("cell", 1, 3) == ("cell", 1, 3)

    with ThreadPoolExecutor(len(games)) as executor:
        list(executor.map(prepare, games))
    assert builds == [MICRO_CONFIG]
    assert all(game._engine._recent == {} for game in games)
    assert len({id(game._engine._recent) for game in games}) == len(games)
    for action in control.legal_moves(control.initial_state()):
        child = control.apply(control.initial_state(), action)
        got = games[0].apply(games[0].initial_state(), action)
        assert got == child
        assert games[0].legal_moves(got) == control.legal_moves(child)
    assert control._engine._recent is None
    assert games[0]._engine._recent
    assert all(game._engine._recent == {} for game in games[1:])


def make_pool(monkeypatch, *, active=24, gpu=True):
    from collections import deque

    # Exercise the event loop independently of CUDA and process startup.
    pool = object.__new__(dispatch.GroupedPairPool)
    pool._group_cuda = gpu
    pool._active = dict.fromkeys(range(active))
    pool._waiting = {}
    pool._deadlines = {}
    pool._results = deque()
    pool._flights = deque()
    monkeypatch.setattr(dispatch, "_GROUP_WAIT", 1.0)
    return pool


def test_one_deadline_for_a_trickle_of_leaves(monkeypatch):
    from types import SimpleNamespace

    pool = make_pool(monkeypatch)
    clock = iter([10, 10.25, 10.75, 11])
    monkeypatch.setattr(dispatch, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    timeouts = []

    def poll(timeout):
        timeouts.append(timeout)
        yield 0, b"x"

    pool._messages = poll

    def handle(port, data):
        if not pool._waiting:
            pool._requeue(1, [])
        pool._waiting[1].append(data)

    pool._handle = handle
    pool._collect()
    assert timeouts == [None, 0.75, 0.25]
    assert len(pool._waiting[1]) == 3


@pytest.mark.parametrize("reason", ["cpu", "tail", "full", "done", "outstanding"])
def test_no_extra_wait_when_there_is_other_work(monkeypatch, reason):
    pool = make_pool(monkeypatch, active=1 if reason == "tail" else 24, gpu=reason != "cpu")
    if reason == "outstanding":
        pool._flights.append(object())
    if reason == "done":
        pool._results.append(("cell", object()))
    count = 8 if reason == "full" else 1
    timeouts = []

    def receive(timeout):
        timeouts.append(timeout)
        pool._requeue(2, [b"q"] * count)
        return False

    pool._receive = receive
    pool._collect()
    assert timeouts == [0 if reason == "outstanding" else None]


def test_flush_on_timeout_or_late_worker_exit(monkeypatch):
    pool = make_pool(monkeypatch)
    pool._requeue(1, [b"q"])
    timeouts = []

    def empty(timeout):
        timeouts.append(timeout)
        return False

    pool._receive = empty
    pool._collect()
    assert len(timeouts) == 2 and timeouts[0] == 0 and 0 < timeouts[1] <= 1.0
    assert pool._waiting == {1: [b"q"]}

    def fail_if_waiting(timeout):
        if timeout:
            raise dispatch.EvalWorkerError("pair worker exited unexpectedly")
        return False

    pool._receive = fail_if_waiting
    with pytest.raises(dispatch.EvalWorkerError, match="exited unexpectedly"):
        pool._collect()


def test_reply_before_launching_a_small_second_group(monkeypatch):
    pool = make_pool(monkeypatch)
    pool._waiting = {2: [b"q"]}
    pool._flights.append(object())
    pool._collect = lambda: None
    pair = ("cell", object())
    pool._reply = lambda: pool._results.append(pair)
    pool._dispatch = lambda: pytest.fail("launched another small group")
    assert pool.next_pair() == pair
    assert pool._waiting == {2: [b"q"]}


def test_different_versions_share_a_wait_budget_but_never_a_forward(monkeypatch):
    from collections import deque
    from types import SimpleNamespace

    pool = make_pool(monkeypatch)
    now = 0.0
    monkeypatch.setattr(dispatch, "time", SimpleNamespace(monotonic=lambda: now))
    pool._slots = deque([0, 1])
    pool._requeue(1, deque([(1, b"a")]))
    now = 0.5
    pool._requeue(2, deque([(2, b"b")] * 10))
    log = []

    def model(version):
        def submit(packets, slot):
            log.append((version, packets, slot))
            return lambda: []

        return SimpleNamespace(submit=submit)

    pool._models = {v: model(v) for v in (1, 2)}
    pool._dispatch()
    assert log == [(2, [b"b"] * 8, 0)]
    assert pool._deadlines == {1: 1.0, 2: 1.5}
    now = 1.0
    pool._dispatch()
    assert log[-1] == (1, [b"a"], 1)
    assert len(pool._waiting[2]) == 2
    assert pool._deadlines == {2: 1.5}


def test_all_active_pairs_waiting_on_different_members_flush(monkeypatch):
    pool = make_pool(monkeypatch, active=6)
    for version in (1, 2, 3):
        pool._requeue(version, [b"a", b"b"])
    assert pool._enough_leaves()
    pool._waiting[3].pop()
    assert not pool._enough_leaves()
