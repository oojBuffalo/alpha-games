"""One fresh network request per search, grouped only across independent games.

Packets stay inside a local pool. A request contains a member number, a
representation flag, a fixed-shape observation, then the current ordered
legal IDs. Its channel has only one outstanding leaf. A reply is the
mover's value followed by exactly those raw logits, all FP32.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
import torch

from core.game import Action, Game, State
from core.network import (
    Network,
    _frozen_bytes,
    _reject_cross_wiring,
    _state_tensor,
    _validated_surface,
)

MAX_GROUP = 8
_SPARSE_LIMIT = 1024
_HEADER = struct.Struct("=IB")
_BYTES = 1
_FLOATS = 2


def request_version(packet: bytes) -> int:
    """Read the first four bytes. Version zero is reserved for worker control messages."""
    if len(packet) < _HEADER.size:
        raise ValueError("truncated worker message")
    return _HEADER.unpack_from(packet)[0]


class LeafCodec:
    """Encode the same adapter observation and callback-time legal set as serial inference."""

    def __init__(self, adapter: Game):
        self.adapter = adapter
        self.shape = (adapter.input_planes, *adapter.input_shape)
        self.surface = (
            adapter.input_planes,
            tuple(adapter.input_shape),
            tuple(adapter.policy_shape),
        )

    def pack(self, version: int, game: Game, state: State) -> tuple[list[Action], bytes]:
        """Keep the order in the playing process and send an independent copy to the parent."""
        if not 0 < version <= 0xFFFFFFFF:
            raise ValueError("expected a published member version")
        _reject_cross_wiring(self.adapter, self.surface, game)
        legal = list(game.legal_moves(state))
        data = _frozen_bytes(self.adapter, state)
        if data is None:
            planes = _state_tensor(self.adapter.encode_state(state), torch.device("cpu"), True)
            if tuple(planes.shape) != self.shape:
                raise ValueError(f"expected encoded shape {self.shape}, got {tuple(planes.shape)}")
            data = planes.contiguous().numpy().tobytes()
            kind = _FLOATS
        else:
            kind = _BYTES
        ids = np.asarray(legal, dtype=np.int32)
        return legal, _HEADER.pack(version, kind) + data + ids.tobytes()


def unpack_reply(legal: list[Action], raw: bytes) -> tuple[float, dict[Action, float]]:
    """Return the mover's value and raw logits in the caller's legal order."""
    if len(raw) != 4 * (len(legal) + 1):
        raise ValueError("wrong number of policy logits in frozen reply")
    values = memoryview(raw).cast("f")
    return values[0], dict(zip(legal, values[1:], strict=True))


class _Row(NamedTuple):
    pixels: memoryview
    packed: bool
    legal: np.ndarray


def _independent_forward(net: Network, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Use row-wise kernels at the two boundaries that changed FP32 results on the target."""
    if len(inputs) == 1:
        return net(inputs)[:2]
    if len(inputs) == MAX_GROUP:
        stem = torch.cat([net.stem(x) for x in inputs.split(1)])
    else:
        stem = net.stem(inputs)
    trunk = net.blocks(stem)
    policy = net.policy_logits(trunk)
    features = torch.cat([net.value_conv(x) for x in trunk.split(1)])
    value = torch.tanh(net.value_fc(features.flatten(1))).squeeze(-1)
    return policy, value


class _Graph:
    """A single buffer slot for one immutable checkpoint and one power-of-two width."""

    def __init__(self, net: Network, device: torch.device, width: int, shape: tuple[int, ...]):
        self.width = width
        self.size = math.prod(shape)
        capacity = min(_SPARSE_LIMIT, net.config.num_actions)
        # Align the first int32 ID even if a board has an odd number of bytes.
        offset = (width * self.size + 3) & ~3
        self.host = torch.zeros(offset + 4 * width * capacity, dtype=torch.uint8, pin_memory=True)
        self.pixels = self.host[: width * self.size].view(width, self.size).numpy()
        self.ids = self.host[offset:].view(torch.int32).view(width, capacity).numpy()
        self.input = torch.zeros_like(self.host, device=device)
        self.output = torch.empty((width, capacity + 1), dtype=torch.float32, pin_memory=True)
        self.done = torch.cuda.Event()
        self.graph = torch.cuda.CUDAGraph()

        def forward():
            self.input.copy_(self.host, non_blocking=True)
            board = self.input[: width * self.size].view(width, *shape).float()
            indices = self.input[offset:].view(torch.int32).view(width, capacity).long()
            policy, value = _independent_forward(net, board)
            answer = torch.cat((value.view(width, 1), policy.gather(1, indices)), dim=1)
            self.output.copy_(answer, non_blocking=True)

        with torch.cuda.device(device), torch.autocast("cuda", enabled=False):
            stream = torch.cuda.Stream()
            current = torch.cuda.current_stream()
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    forward()
                # Warmup also writes the pinned reply buffer.
                stream.synchronize()
                with torch.cuda.graph(self.graph, stream=stream):
                    forward()
            current.wait_stream(stream)

    def start(self, rows: list[_Row]) -> Callable[[], list[bytes]]:
        """Fill every graph lane before launch, including the unused tail of a partial group."""
        for i, row in enumerate(rows):
            self.pixels[i] = np.frombuffer(row.pixels, dtype=np.uint8)
            n = len(row.legal)
            self.ids[i, :n] = row.legal
            self.ids[i, n:] = row.legal[0]
        if len(rows) < self.width:
            self.pixels[len(rows) :] = self.pixels[len(rows) - 1]
            self.ids[len(rows) :] = self.ids[len(rows) - 1]
        self.graph.replay()
        self.done.record()

        def read():
            self.done.synchronize()
            output = self.output.numpy()
            return [output[i, : len(row.legal) + 1].tobytes() for i, row in enumerate(rows)]

        return read


class FrozenBatch:
    """Serve independent requests for one member, using at most two simultaneous transfers.

    The dispatcher owns the network and serializes submissions. Each slot
    remains busy until its consumer has copied out the reply. CPU, float
    observations, flat heads and oversized legal sets use complete individual
    forwards on the configured device. No input state or result is memoized.
    """

    def __init__(self, net: Network, game: Game, device: str, version: int):
        if not 0 < version <= 0xFFFFFFFF:
            raise ValueError("expected a published member version")
        planes, shape, _ = _validated_surface(net, game)
        self.shape = (planes, *shape)
        self.size = math.prod(self.shape)
        self.device = torch.device(device)
        self.net = net.to(self.device).eval()
        self.version = version
        self._graphs: dict[tuple[int, int], _Graph] = {}
        self._busy: set[int] = set()
        self._closed = False

    def _decode(self, raw: bytes) -> _Row:
        if len(raw) < _HEADER.size:
            raise ValueError("truncated frozen request")
        version, kind = _HEADER.unpack_from(raw)
        if version != self.version or kind not in (_BYTES, _FLOATS):
            raise ValueError("frozen request for the wrong member or unknown representation")
        end = _HEADER.size + self.size * (1 if kind == _BYTES else 4)
        if end >= len(raw) or (len(raw) - end) % 4:
            raise ValueError("malformed observation or legal list")
        ids = np.frombuffer(raw, offset=end, dtype=np.int32)
        if ids.min() < 0 or ids.max() >= self.net.config.num_actions:
            raise ValueError("legal ID outside the policy head")
        return _Row(memoryview(raw)[_HEADER.size : end], kind == _BYTES, ids)

    @torch.inference_mode()
    def _individual(self, rows: list[_Row]) -> list[bytes]:
        replies = []
        with torch.autocast(self.device.type, enabled=False):
            for row in rows:
                dtype = torch.uint8 if row.packed else torch.float32
                host = torch.frombuffer(bytearray(row.pixels), dtype=dtype).view(1, *self.shape)
                policy, value, _ = self.net(host.float().to(self.device))
                idx = torch.tensor(row.legal, dtype=torch.long, device=self.device)
                result = torch.cat((value, policy[0].index_select(0, idx)))
                replies.append(result.cpu().numpy().tobytes())
        return replies

    @torch.inference_mode()
    def submit(self, requests: Sequence[bytes], slot: int) -> Callable[[], list[bytes]]:
        """Start a group and return its single-use completion function."""
        if self._closed:
            raise RuntimeError("frozen batch is closed")
        if slot not in (0, 1) or not 1 <= len(requests) <= MAX_GROUP:
            raise ValueError("invalid group size or slot")
        if slot in self._busy:
            raise RuntimeError("frozen slot still busy")
        rows = [self._decode(raw) for raw in requests]
        grouped = (
            self.device.type == "cuda"
            and self.net.config.spatial_policy
            and all(r.packed and len(r.legal) <= _SPARSE_LIMIT for r in rows)
        )
        if grouped:
            width = 1 << (len(rows) - 1).bit_length()
            key = (slot, width)
            first = key not in self._graphs
            with torch.cuda.device(self.device):
                if first:
                    self._graphs[key] = _Graph(self.net, self.device, width, self.shape)
                read = self._graphs[key].start(rows)
        else:
            replies = self._individual(rows)

        self._busy.add(slot)
        consumed = False

        def finish() -> list[bytes]:
            nonlocal consumed
            if consumed or self._closed:
                raise RuntimeError("frozen group already consumed or closed")
            consumed = True
            try:
                if not grouped:
                    return replies
                result = read()
                if first and result != self._individual(rows):
                    raise RuntimeError(
                        "grouped CUDA results disagree with individual FP32 inference"
                    )
                return result
            except BaseException:
                # Do not reuse an unverified graph or a failed transfer.
                self.close()
                raise
            finally:
                self._busy.discard(slot)

        return finish

    def close(self) -> None:
        """Drain any outstanding DMA before releasing graph-owned storage on abort."""
        if self._busy and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self._graphs.clear()
        self._busy.clear()
        self._closed = True
