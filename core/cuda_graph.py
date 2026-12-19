"""CUDA storage for an immutable model, a fixed row count and one sparse read.

The owner chooses the forward, precision, row layout and completion policy.
Each slot keeps the captured model alive. The owner must leave its weights
unchanged and keep the slot until any outstanding transfers have finished.
Serialize writes to a slot through readback.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch

from core.network import Network


class SparseGraph:
    """One graph with aligned host and device storage private to its owner."""

    @torch.inference_mode()
    def __init__(
        self,
        net: Network,
        device: torch.device,
        width: int,
        capacity: int,
        *,
        forward: Callable[[Network, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        amp: bool,
        blocking: bool,
    ):
        shape = (net.config.input_planes, *net.config.input_shape)
        # Replay uses the captured parameter addresses without calling net again.
        self._net = net
        self.width = width
        self.size = math.prod(shape)
        # Align the first int32 ID even if a board has an odd number of bytes.
        offset = (width * self.size + 3) & ~3
        self.host = torch.zeros(
            offset + 4 * width * capacity, dtype=torch.uint8, device="cpu", pin_memory=True
        )
        self.pixels = self.host[: width * self.size].view(width, self.size).numpy()
        self.ids = self.host[offset:].view(torch.int32).view(width, capacity).numpy()
        self.input = torch.zeros_like(self.host, device=device)
        self.output = torch.empty(
            (width, capacity + 1), dtype=torch.float32, device="cpu", pin_memory=True
        )
        self.done = torch.cuda.Event(blocking=blocking)
        self.graph = torch.cuda.CUDAGraph()

        def transfer():
            self.input.copy_(self.host, non_blocking=True)
            board = self.input[: width * self.size].view(width, *shape).float()
            indices = self.input[offset:].view(torch.int32).view(width, capacity).long()
            policy, value = forward(net, board)
            answer = torch.cat((value.view(width, 1), policy.gather(1, indices)), dim=1)
            self.output.copy_(answer.float(), non_blocking=True)

        # Capture casts inside the graph. A temporary weight cache from a
        # previous forward must not own storage used by future replays.
        with torch.cuda.device(device), torch.autocast("cuda", enabled=amp, cache_enabled=False):
            stream = torch.cuda.Stream()
            current = torch.cuda.current_stream()
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                try:
                    for _ in range(3):
                        transfer()
                finally:
                    # Even an interrupted warmup can have pinned writes in flight.
                    stream.synchronize()
                with torch.cuda.graph(self.graph, stream=stream):
                    transfer()
            current.wait_stream(stream)

    def launch(self) -> None:
        """Submit on the current stream for the model's device."""
        with torch.cuda.device(self.input.device):
            try:
                self.graph.replay()
                self.done.record()
            except BaseException:
                # A transfer may have started before the event was recorded.
                torch.cuda.synchronize(self.input.device)
                raise

    def read(self) -> np.ndarray:
        """Return the host view after both transfers. Copy before reusing this slot."""
        try:
            self.done.synchronize()
        except BaseException:
            torch.cuda.synchronize(self.input.device)
            raise
        return self.output.numpy()
