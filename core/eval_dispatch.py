"""Spawned CPU pair players with a single parent serving frozen inference.

Each channel carries a single active pair. A lane either reports its
result or sends one leaf and blocks for its own response. This is the
back pressure on grouped inference, even if the parent is writing a
report. Pair records still go through the normal ordered cell appender.
"""

from __future__ import annotations

import gc
import json
import multiprocessing
import selectors
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from contextlib import closing
from typing import NamedTuple

import torch

from core.eval_channel import Channel, worker_pair
from core.eval_inference import MAX_GROUP, FrozenBatch, request_version
from core.eval_store import PairRecord, parse_cell_id

Exchange = Callable[[bytes], bytes]
Play = Callable[[str, int, int], PairRecord]

# The first four bytes of a request are a positive checkpoint version.
_READY = bytes(4) + b"R"
_RESULT = bytes(4) + b"M"
_ERROR = bytes(4) + b"E"

_GROUP_WAIT = 0.002


class EvalWorkerError(RuntimeError):
    """A pair worker failed or died. The harness stops to avoid leaving a gap."""


def _lane(port: Channel, prepare: Callable[[Exchange], Play]) -> None:
    def exchange(packet: bytes) -> bytes:
        port.send_bytes(packet)
        return port.recv_bytes()

    with closing(port):
        try:
            play = prepare(exchange)
            port.send_bytes(_READY)
            while (task := port.recv()) is not None:
                record = play(*task)
                port.send_bytes(_RESULT + json.dumps(record.to_dict()).encode())
        except (EOFError, BrokenPipeError):
            # A failed peer is also visible to the parent as EOF.
            return
        except BaseException:
            port.send_bytes(_ERROR + traceback.format_exc().encode())


def _worker(ports: list[Channel], prepare: Callable[[Exchange], Play], threads: int) -> None:
    torch.set_num_threads(threads)
    if torch.get_num_threads() != threads:
        raise EvalWorkerError("worker did not apply the requested torch thread count")
    lanes = [threading.Thread(target=_lane, args=(port, prepare)) for port in ports]
    # Several live search trees share the same process. Walking them at
    # every small allocation burst stalls all lanes. Leave cyclic GC on
    # and preserve a disabled or already higher threshold.
    prior = gc.get_threshold()
    try:
        if prior[0]:
            gc.set_threshold(max(prior[0], 80_000), *prior[1:])
        for lane in lanes:
            lane.start()
        for lane in lanes:
            lane.join()
    finally:
        gc.set_threshold(*prior)


class _Task(NamedTuple):
    cell: str
    version: int
    index: int
    history: int | None
    rung: int

    def order(self):
        # Keep the historical networks busy together. Interleave the other
        # cells by index to avoid a tail of only expensive search pairs.
        if self.history is not None:
            return self.version, 0, self.history, self.index, self.cell
        return self.version, 1, self.index, -self.rung, self.cell


class _Flight(NamedTuple):
    slot: int
    ports: list[Channel]
    finish: Callable[[], list[bytes]]


class GroupedPairPool:
    """Play concurrent independent pairs under a shared frozen inference owner.

    The caller submits a whole poll or benchmark, then consumes exactly
    one result per submitted task before starting the next poll.
    """

    def __init__(
        self,
        workers: int,
        pairs_per_worker: int,
        threads: int,
        *,
        prepare: Callable[[Exchange], Play],
        load: Callable[[int, bool], FrozenBatch],
        historical_version: Callable[[str], int | None],
        pair_seed: Callable[[str, int], int],
        group_cuda: bool = False,
    ):
        self._group_cuda = group_cuda
        self._load = load
        self._historical_version = historical_version
        self._pair_seed = pair_seed
        self._ports: list[Channel] = []
        self._workers: list[multiprocessing.Process] = []
        self._selector = selectors.DefaultSelector()
        self._models: dict[int, FrozenBatch] = {}
        self._pending: deque[_Task] = deque()
        self._active: dict[Channel, _Task] = {}
        self._results: deque[tuple[str, PairRecord]] = deque()
        self._waiting: dict[int, deque[tuple[Channel, bytes]]] = {}
        self._deadlines: dict[int, float] = {}
        self._flights: deque[_Flight] = deque()
        self._slots = deque([0, 1])
        self._member = None
        ctx = multiprocessing.get_context("spawn")
        groups: list[list[Channel]] = [[] for _ in range(workers)]
        try:
            # Round-robin, even when there are fewer tasks than lanes.
            for _ in range(pairs_per_worker):
                for group in groups:
                    ours, theirs = worker_pair(ctx) if group_cuda else ctx.Pipe()
                    self._ports.append(ours)
                    group.append(theirs)
                    self._selector.register(ours, selectors.EVENT_READ, ours)
            for group in groups:
                worker = ctx.Process(target=_worker, args=(group, prepare, threads))
                worker.start()
                self._workers.append(worker)
                self._selector.register(worker.sentinel, selectors.EVENT_READ)
                for port in group:
                    port.close()
            starting = set(self._ports)
            while starting:
                for port, packet in self._messages():
                    if packet != _READY or port not in starting:
                        raise EvalWorkerError("unexpected pair worker handshake")
                    starting.remove(port)
        except BaseException:
            self.close(abort=True)
            raise
        finally:
            for group in groups:
                for port in group:
                    port.close()

    def _messages(self, timeout: float | None = None):
        for key, _ in self._selector.select(timeout):
            port = key.data
            if port is None:
                raise EvalWorkerError("pair worker exited unexpectedly")
            try:
                packet = port.recv_bytes()
            except (EOFError, OSError) as exc:
                raise EvalWorkerError("lost pair worker connection") from exc
            if packet.startswith(_ERROR):
                raise EvalWorkerError(packet[len(_ERROR) :].decode(errors="replace"))
            yield port, packet

    def submit(self, cell_id: str, version: int, pair_index: int) -> None:
        """Add one absolute pair index from a validated schedule."""
        parsed = parse_cell_id(cell_id)
        history = self._historical_version(parsed.opponent_id)
        if parsed.candidate_version != version or (
            history is not None and not 0 < history < version
        ):
            raise EvalWorkerError(f"invalid evaluation versions for {cell_id!r}")
        self._pending.append(_Task(cell_id, version, pair_index, history, parsed.rung))

    def _release_models(self) -> None:
        while self._models:
            self._models.popitem()[1].close()

    def _start_member(self) -> None:
        if not self._pending:
            raise EvalWorkerError("no pending pair")
        self._pending = deque(sorted(self._pending, key=_Task.order))
        self._member = self._pending[0].version
        self._models[self._member] = self._load(self._member, False)
        for port in self._ports:
            self._assign(port)

    def _assign(self, port: Channel) -> None:
        if not self._pending or self._pending[0].version != self._member:
            return
        task = self._pending.popleft()
        if task.history is not None and task.history not in self._models:
            self._models[task.history] = self._load(task.history, True)
        self._active[port] = task
        port.send((task.cell, task.version, task.index))

    def _handle(self, port: Channel, packet: bytes) -> None:
        task = self._active.get(port)
        if task is None:
            raise EvalWorkerError("unsolicited pair worker message")
        if packet.startswith(_RESULT):
            record = PairRecord.from_dict(json.loads(packet[len(_RESULT) :]))
            if record.pair_index != task.index or record.pair_seed != self._pair_seed(
                task.cell, task.index
            ):
                raise EvalWorkerError(f"wrong pair for {task.cell!r} at index {task.index}")
            self._results.append((task.cell, record))
            del self._active[port]
            self._assign(port)
            if not self._active:
                self._release_models()
            return
        version = request_version(packet)
        if version != task.version and version != task.history:
            raise EvalWorkerError("request outside the scheduled pair")
        if version not in self._waiting:
            self._requeue(version, deque())
        self._waiting[version].append((port, packet))

    def _requeue(self, version: int, requests: deque[tuple[Channel, bytes]]) -> None:
        self._waiting[version] = requests
        if self._group_cuda:
            self._deadlines[version] = time.monotonic() + _GROUP_WAIT

    def _enough_leaves(self) -> bool:
        # Each pair can contribute one leaf. Near the tail, flush
        # once all but one can use the same network, or everyone is waiting.
        count = len(self._active)
        target = min(MAX_GROUP, max(1, count - 1))
        return sum(map(len, self._waiting.values())) >= count or any(
            len(q) >= target for q in self._waiting.values()
        )

    def _receive(self, timeout: float | None) -> bool:
        received = False
        for port, packet in self._messages(timeout):
            self._handle(port, packet)
            received = True
        return received

    def _collect(self) -> None:
        self._receive(0 if self._waiting or self._flights else None)
        if not self._group_cuda or not self._waiting or self._flights or self._results:
            return
        # A single deadline bounds the whole group, even with a trickle
        # of requests. Keep checking the same worker-exit sentinels.
        deadline = next(iter(self._deadlines.values()))
        while not self._results and not self._enough_leaves():
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._receive(remaining):
                break

    def _dispatch(self) -> None:
        version = next(iter(self._waiting))
        if self._group_cuda:
            # Prefer the fullest network only until the oldest reaches its
            # deadline. A remainder goes to the back for a fair next turn.
            if time.monotonic() < self._deadlines[version]:
                version = max(self._waiting, key=lambda v: len(self._waiting[v]))
            del self._deadlines[version]
        queue = self._waiting.pop(version)
        group = [queue.popleft() for _ in range(min(len(queue), MAX_GROUP))]
        if queue:
            self._requeue(version, queue)
        slot = self._slots.popleft()
        finish = self._models[version].submit([packet for _, packet in group], slot)
        self._flights.append(_Flight(slot, [port for port, _ in group], finish))

    def _reply(self) -> None:
        slot, ports, finish = self._flights.popleft()
        for port, packet in zip(ports, finish(), strict=True):
            port.send_bytes(packet)
        self._slots.append(slot)

    def next_pair(self) -> tuple[str, PairRecord]:
        """Serve leaves until at least one complete mirrored pair is available."""
        try:
            while not self._results:
                if not self._active:
                    self._start_member()
                self._collect()
                # Release the earlier transfer before waiting for more
                # work. Its replies can make additional pairs runnable.
                if self._group_cuda and self._flights and not self._enough_leaves():
                    self._reply()
                elif self._waiting:
                    self._dispatch()
                    if not self._slots:
                        self._reply()
                elif self._flights:
                    self._reply()
            return self._results.popleft()
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            raise EvalWorkerError("lost pair worker during play") from exc

    def close(self, *, abort: bool = False) -> None:
        """Stop children and drain any in-flight copies, including on failure."""
        self._selector.close()
        try:
            if not abort:
                if self._pending or self._active or self._results or self._flights or self._waiting:
                    raise EvalWorkerError("closing with unfinished pairs")
                for port in self._ports:
                    port.send(None)
        finally:
            for port in self._ports:
                port.close()
            for worker in self._workers:
                if abort and worker.is_alive():
                    worker.terminate()
            for worker in self._workers:
                worker.join(timeout=5)
                if worker.is_alive():
                    worker.kill()
                    worker.join()
            self._release_models()
        if not abort and any(worker.exitcode != 0 for worker in self._workers):
            raise EvalWorkerError("worker failed during shutdown")
