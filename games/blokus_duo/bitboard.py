"""Blokus rules over board-sized integers (design §6.3).

Bit r*W + c denotes a board cell. The perft generator uses precomputed
placement and halo masks per action. The game engine checks all anchors
of one orientation together, using the same occupancy and contact rules.
Both paths share only the action codec and piece data with the oracle.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache

from games.blokus_duo.actions import action_codec
from games.blokus_duo.config import FULL_CONFIG, BlokusConfig
from games.blokus_duo.pieces import build_pieces

MONOMINO = 0

_ORTH = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIAG = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def cells_to_bb(cells, board_size: int = FULL_CONFIG.board_size) -> int:
    """Pack ``(row, col)`` cells into an occupancy int (bit = ``r*board_size + c``).

    Args:
        cells: Iterable of on-board ``(row, col)`` tuples.
        board_size: Row stride of the layout; defaults to the full game's 14
            (a 196-bit board).

    Returns:
        The occupancy bitboard.
    """
    bb = 0
    for r, c in cells:
        bb |= 1 << (r * board_size + c)
    return bb


def _halo(cells, offsets, board_size: int) -> int:
    placement = set(cells)
    halo = 0
    for r, c in cells:
        for dr, dc in offsets:
            nr, nc = r + dr, c + dc
            if 0 <= nr < board_size and 0 <= nc < board_size and (nr, nc) not in placement:
                halo |= 1 << (nr * board_size + nc)
    return halo


@cache
def build_piece_action_tables(
    config: BlokusConfig = FULL_CONFIG,
) -> tuple[tuple[tuple[int, int, int, int], ...], ...]:
    """Build ``config``'s per-piece mask table, once per config.

    Args:
        config: The instance config; defaults to the full 14×14 game.

    Returns:
        Per piece (in the config's piece order), the tuple of
        ``(action_id, placement_bb, ortho_halo_bb, diag_halo_bb)`` rows for
        every in-bounds placement of that piece — piece availability prunes
        whole blocks at once.
    """
    codec = action_codec(config)
    board_size = config.board_size
    per_piece: list[list[tuple[int, int, int, int]]] = [[] for _ in build_pieces(config)[0]]
    for a in codec.in_bounds_actions:
        cells = codec.action_cells(a)
        per_piece[codec.action_piece(a)].append(
            (
                a,
                cells_to_bb(cells, board_size),
                _halo(cells, _ORTH, board_size),
                _halo(cells, _DIAG, board_size),
            )
        )
    return tuple(tuple(rows) for rows in per_piece)


# The full game's table — the M1 module surface (used by the perft generator).
PIECE_ACTION_TABLES = build_piece_action_tables(FULL_CONFIG)


@cache
def _anchor_tables(config: BlokusConfig):
    """Group each orientation's in-bounds anchor mask and cell offsets by piece."""
    codec = action_codec(config)
    anchors = [0] * codec.num_orientations
    for action in codec.in_bounds_actions:
        cell, orientation = divmod(action, codec.num_orientations)
        anchors[orientation] |= 1 << cell
    pieces = [[] for _ in build_pieces(config)[0]]
    for orientation, cells in enumerate(codec.orientation_cells):
        offsets = tuple(r * config.board_size + c for r, c in cells)
        piece = codec.orientation_piece[orientation]
        pieces[piece].append((orientation, anchors[orientation], offsets))
    return tuple(tuple(group) for group in pieces)


class BitboardEngine:
    """Mask-based rules engine over the shared state tuple (occupancies as ints).

    Board dims, start squares, the action codec and the per-piece mask tables are
    instance state derived from the config, so one class serves the full game and
    any reduced instance (§5.3).

    Args:
        config: The instance config; defaults to the full 14×14 game.

    Attributes:
        config: The config this engine plays.
    """

    def __init__(self, config: BlokusConfig = FULL_CONFIG):
        self.config = config
        self._codec = action_codec(config)
        self._board_size = config.board_size
        self._pieces = build_pieces(config)[0]
        self._anchors = _anchor_tables(config)
        n = self._board_size
        self._board_mask = (1 << (n * n)) - 1
        self._left = sum(1 << (r * n) for r in range(n))
        self._right = self._left << (n - 1)
        self._starts = cells_to_bb(config.start_squares, n)
        # Piece index of the monomino, or None if this instance has no size-1
        # piece (pieces sort by size, so it can only be index 0).
        self._monomino = MONOMINO if len(self._pieces[0]) == 1 else None

    def initial_state(self):
        """Return the start state (empty boards, full inventories, P1 to move)."""
        full = frozenset(range(len(self._pieces)))
        return (0, 0, full, full, False, False, 0, False)

    def _legal_anchors(self, state, player: int) -> Iterator[tuple[int, int]]:
        """Yield (orientation, anchor mask) for each orientation with a legal placement."""
        own = state[player]
        width = self._board_size
        # Mask the edge columns so horizontal neighbors cannot wrap between rows.
        sides = ((own & ~self._left) >> 1) | ((own & ~self._right) << 1)
        blocked = own | state[1 - player] | sides | (own >> width) | (own << width)
        targets = ((sides >> width) | (sides << width)) if own else self._starts
        targets &= self._board_mask & ~blocked
        if not targets:
            return

        for piece in state[2 + player]:
            for orientation, in_bounds, offsets in self._anchors[piece]:
                # Shift each cell's constraints back to its candidate anchor.
                # Any contact suffices, but a single blocked cell vetoes the placement.
                contact = conflict = 0
                for offset in offsets:
                    contact |= targets >> offset
                    conflict |= blocked >> offset
                legal = in_bounds & contact & ~conflict
                if legal:
                    yield orientation, legal

    def has_legal_action(self, state, player: int) -> bool:
        """Pass resolution can stop at the first playable orientation."""
        return next(self._legal_anchors(state, player), None) is not None

    def legal_actions(self, state, player: int) -> list[int]:
        """Return sorted legal action ids for either player, independent of the mover."""
        actions = []
        count = self._codec.num_orientations
        for orientation, anchors in self._legal_anchors(state, player):
            while anchors:
                cell = anchors.bit_length() - 1
                actions.append(cell * count + orientation)
                anchors ^= 1 << cell
        actions.sort()
        return actions

    def place(self, state, action: int):
        """Apply ``action`` for the mover ``state[6]``; no normalization (adapter's job).

        Args:
            state: Engine state tuple.
            action: A legal flat action id for the mover.

        Returns:
            The successor state tuple with ``to_play``/``terminal`` carried
            unchanged; the monomino-last flag is set iff the monomino empties
            the inventory on this placement.
        """
        player = state[6]
        piece = self._codec.action_piece(action)
        inv = state[2 + player] - {piece}
        parts = list(state)
        parts[player] = state[player] | cells_to_bb(
            self._codec.action_cells(action), self._board_size
        )
        parts[2 + player] = inv
        parts[4 + player] = piece == self._monomino and not inv
        return tuple(parts)

    def scores(self, state) -> tuple[int, int]:
        """Return the official scores ``(score_p0, score_p1)`` (§4).

        Args:
            state: Engine state tuple.

        Returns:
            Per-player integer scores: −1 per unplaced square, +15 all placed,
            +5 more with the monomino-last flag.
        """
        out = []
        for p in (0, 1):
            inv = state[2 + p]
            if inv:
                out.append(-sum(len(self._pieces[i]) for i in inv))
            else:
                out.append(20 if state[4 + p] else 15)
        return tuple(out)
