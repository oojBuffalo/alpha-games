"""Local evaluation messages, including split transfers and interrupted peers."""

from __future__ import annotations

import errno
import multiprocessing
import selectors
import socket
import struct
from collections import deque
from contextlib import closing
from types import SimpleNamespace

import pytest

from core import eval_channel as wire


class _Records:
    """A deterministic record transport for hosts without Unix packet sockets."""

    def __init__(self):
        self.records = deque()

    def sendall(self, packet):
        self.records.append(packet)

    def recv(self, size):
        return self.records.popleft()[:size] if self.records else b""


def test_record_boundaries_round_trip_empty_normal_and_large_messages():
    channel = _Records()
    port = wire._PacketPort(channel)
    sizes = [0, 1, 8192, wire._CHUNK - 1, wire._CHUNK, wire._CHUNK + 1, 4 * wire._CHUNK, 0]
    messages = [bytes(range(256)) * (n // 256) + bytes(range(n % 256)) for n in sizes]
    for raw in messages:
        port.send_bytes(raw)
    assert [port.recv_bytes() for _ in messages] == messages
    with pytest.raises(EOFError):
        port.recv_bytes()


@pytest.mark.parametrize(
    "packet",
    [b"\x02", b"\x01", b"\x01short", bytes(wire._CHUNK + 1), b"\x01" + bytes(wire._CHUNK * 2)],
)
def test_invalid_frame_cannot_become_a_short_message(packet):
    channel = _Records()
    channel.sendall(packet)
    with pytest.raises(OSError, match="invalid evaluation worker packet"):
        wire._PacketPort(channel).recv_bytes()


def test_disconnect_mid_message_is_not_a_successful_read():
    channel = _Records()
    channel.sendall(b"\x01" + bytes(wire._CHUNK))
    with pytest.raises(EOFError):
        wire._PacketPort(channel).recv_bytes()


@pytest.mark.parametrize("host", ["linux", "darwin"])
def test_ordinary_pipe_remains_available(monkeypatch, host):
    monkeypatch.setattr(wire, "sys", SimpleNamespace(platform=host))
    marker = object()

    def denied(*args):
        assert host == "linux"
        raise OSError(errno.EPROTONOSUPPORT, "unavailable")

    monkeypatch.setattr(socket, "socketpair", denied)
    assert wire.worker_pair(SimpleNamespace(Pipe=lambda: marker)) is marker


def test_an_exhausted_process_cannot_silently_change_transport(monkeypatch):
    monkeypatch.setattr(wire, "sys", SimpleNamespace(platform="linux"))

    def failed(*args):
        raise OSError(errno.EMFILE, "no descriptors")

    monkeypatch.setattr(socket, "socketpair", failed)
    monkeypatch.setattr(socket, "SOCK_SEQPACKET", 5, raising=False)
    with pytest.raises(OSError, match="no descriptors"):
        wire.worker_pair(SimpleNamespace(Pipe=lambda: None))


def _echo(port):
    with closing(port):
        assert tuple(port.recv()) == ("round trip ↓", 3, 23)
        for _ in range(5):
            port.send_bytes(port.recv_bytes())
        assert port.recv() is None


def test_channel_survives_spawn_and_reports_the_last_writer_exiting():
    ctx = multiprocessing.get_context("spawn")
    parent, child = wire.worker_pair(ctx)
    worker = ctx.Process(target=_echo, args=(child,))
    with closing(parent), closing(child), selectors.DefaultSelector() as selector:
        selector.register(parent, selectors.EVENT_READ)
        worker.start()
        child.close()
        try:
            parent.send(("round trip ↓", 3, 23))
            for n in (0, 1, wire._CHUNK, wire._CHUNK + 1, 8 * wire._CHUNK + 23):
                data = bytes([n % 256]) * n
                parent.send_bytes(data)
                assert selector.select(20)
                assert parent.recv_bytes() == data
            parent.send(None)
            assert selector.select(20)
            with pytest.raises(EOFError):
                parent.recv_bytes()
        finally:
            worker.join(timeout=10)
            if worker.is_alive():
                worker.kill()
                worker.join()
    assert worker.exitcode == 0


def _fake_player(exchange):
    from core.eval_store import GameRecordSnapshot, PairRecord

    def play(cell, version, index):
        query = struct.pack("=IB", version, 1) + bytes([index]) * (2 * wire._CHUNK + index)
        assert exchange(query) == query[::-1]
        game = GameRecordSnapshot(plies=8, opening=index)
        return PairRecord(index, index + 10, 1.0, (game, game))

    return play


def test_grouped_dispatch_routes_split_requests_and_replies_without_a_gpu(monkeypatch):
    from core import eval_dispatch

    opened = []

    def pair(ctx):
        endpoints = wire.worker_pair(ctx)
        opened.append(endpoints)
        return endpoints

    def submit(requests, slot):
        return lambda: [q[::-1] for q in requests]

    monkeypatch.setattr(eval_dispatch, "worker_pair", pair)
    pool = eval_dispatch.GroupedPairPool(
        1,
        2,
        1,
        prepare=_fake_player,
        load=lambda *_: SimpleNamespace(submit=submit, close=lambda: None),
        historical_version=lambda _: None,
        pair_seed=lambda cell, index: index + 10,
        group_cuda=True,
    )
    cell = "rung6-v1-2|random"
    succeeded = False
    try:
        for index in range(5):
            pool.submit(cell, 2, index)
        played = [pool.next_pair() for _ in range(5)]
        assert sorted((key, r.pair_index) for key, r in played) == [(cell, i) for i in range(5)]
        succeeded = True
    finally:
        pool.close(abort=not succeeded)
    assert len(opened) == 2
