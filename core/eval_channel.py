"""Message channels between a grouped evaluation worker and its parent."""

from __future__ import annotations

import errno
import json
import socket
import sys
from multiprocessing.connection import Connection
from multiprocessing.context import BaseContext

# Keep a full observation and its legal IDs in one local packet in the
# common case. Results, diagnostics and larger games can span packets.
_CHUNK = 16_384


class _PacketPort:
    """One writer in each direction, with at most one outstanding request.

    A one-byte tag distinguishes a short final record (including an empty
    payload) from both a continuation and the peer closing its socket.
    """

    def __init__(self, channel: socket.socket):
        self._socket = channel

    def fileno(self) -> int:
        return self._socket.fileno()

    def close(self) -> None:
        self._socket.close()

    def send(self, task: tuple[str, int, int] | None) -> None:
        self.send_bytes(json.dumps(task).encode())

    def recv(self):
        return json.loads(self.recv_bytes())

    def send_bytes(self, message: bytes) -> None:
        start = 0
        while len(message) - start >= _CHUNK:
            self._socket.sendall(b"\x01" + message[start : start + _CHUNK])
            start += _CHUNK
        self._socket.sendall(b"\x00" + message[start:])

    def recv_bytes(self) -> bytes:
        parts = []
        while True:
            # One extra byte detects an oversized packet even if recv truncated it.
            packet = self._socket.recv(_CHUNK + 2)
            if not packet:
                raise EOFError
            if packet[0] == 0 and len(packet) <= _CHUNK:
                if not parts:
                    return packet[1:]
                parts.append(packet[1:])
                return b"".join(parts)
            if packet[0] != 1 or len(packet) != _CHUNK + 1:
                raise OSError("invalid evaluation worker packet")
            parts.append(packet[1:])


Channel = Connection | _PacketPort


def worker_pair(ctx: BaseContext) -> tuple[Channel, Channel]:
    """Use local record boundaries on Linux. Keep pipes on other hosts."""
    if sys.platform == "linux" and hasattr(socket, "SOCK_SEQPACKET"):
        try:
            left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        except OSError as exc:
            if exc.errno not in (
                errno.EAFNOSUPPORT,
                errno.EPROTONOSUPPORT,
                errno.ESOCKTNOSUPPORT,
                errno.EOPNOTSUPP,
                errno.EACCES,
                errno.EPERM,
            ):
                raise
            return ctx.Pipe()
        return _PacketPort(left), _PacketPort(right)
    return ctx.Pipe()
