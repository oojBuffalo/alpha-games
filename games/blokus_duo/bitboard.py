"""Blokus rules over board-sized integers (design §6.3).

Bit r*W + c denotes a board cell. The perft generator uses precomputed
placement and halo masks per action. The game engine uses placement masks indexed
by action ID for move lists. Passes use a known mask when available,
otherwise an orientation scan. Both paths share only the action codec
and piece data with the oracle.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache, lru_cache
from random import Random

from games.blokus_duo.actions import action_codec
from games.blokus_duo.config import FULL_CONFIG, BlokusConfig
from games.blokus_duo.pieces import build_pieces

MONOMINO = 0

# (available, legal) by player, independent of the current turn and scoring flags.
_Placements = tuple[tuple[int, int], tuple[int, int]]
_RECENT_LIMIT = 256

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


@lru_cache(maxsize=1)
def _action_tables(config: BlokusConfig):
    """Index in-bounds placements by covered square and piece for one board size.

    Each bit is the codec's flat action ID. Precompute the union for every
    group of four squares to look up contacts and exclusions
    without walking the full set of occupied squares. The last group is padded.
    """
    covered = [0] * (config.board_size**2)
    pieces = []
    for rows in build_piece_action_tables(config):
        actions = 0
        for action, placement, _, _ in rows:
            bit = 1 << action
            actions |= bit
            while placement:
                cell = placement.bit_length() - 1
                covered[cell] |= bit
                placement ^= 1 << cell
        pieces.append(actions)

    covered.extend([0] * (-len(covered) % 8))
    groups = []
    for start in range(0, len(covered), 4):
        unions = [0]
        for mask in covered[start : start + 4]:
            unions += [value | mask for value in unions]
        groups.append(tuple(unions))
    return tuple(zip(groups[::2], groups[1::2], strict=True)), tuple(pieces)


@lru_cache(maxsize=1)
def _rollout_tables(config: BlokusConfig):
    """Index fixed placement effects only for workers that run uniform playouts."""
    groups, pieces = _action_tables(config)
    in_bounds = 0
    for mask in pieces:
        in_bounds |= mask

    placements = {}
    for piece, rows in enumerate(build_piece_action_tables(config)):
        for action, placement, sides, corners in rows:
            # Complement inside the finite action space so the hot loop only
            # intersects positive integers. The opponent keeps its own piece.
            own = in_bounds ^ (pieces[piece] | _covering_actions(groups, placement | sides))
            other = in_bounds ^ _covering_actions(groups, placement)
            contacts = _covering_actions(groups, corners)
            placements[action] = piece, placement, own, other, contacts
    return placements


def _covering_actions(groups, cells: int) -> int:
    """Union the placements covering any marked cell in a board bitmap."""
    actions = 0
    for (low, high), byte in zip(groups, cells.to_bytes(len(groups), "little"), strict=True):
        if byte:
            actions |= low[byte & 15] | high[byte >> 4]
    return actions


_BLOCK_BITS = 256
_BELOW_BIT = tuple((1 << bit) - 1 for bit in range(_BLOCK_BITS))


@lru_cache(maxsize=128)
def _action_block(index: int) -> tuple[int, int, tuple[int, ...]]:
    """Start, mask of earlier blocks and absolute action IDs. The full board uses 70 blocks."""
    start = index * _BLOCK_BITS
    return start, (1 << start) - 1, tuple(range(start, start + _BLOCK_BITS))


@lru_cache(maxsize=4096)
def _descending_ids(index: int, group: int) -> tuple[int, ...]:
    """Expand one aligned block. Its offset and bits fully determine the IDs."""
    ids = _action_block(index)[2]
    actions = []
    while group:
        bit = group.bit_length() - 1
        actions.append(ids[bit])
        group &= _BELOW_BIT[bit]
    return tuple(actions)


_REGION_BLOCKS = 16
_REGION_BITS = _REGION_BLOCKS * _BLOCK_BITS


def _descending_blocks(mask: int, first_block: int) -> list[int]:
    """Expand a mask relative to the start of an aligned region."""
    actions = []
    while mask:
        index = (mask.bit_length() - 1) // _BLOCK_BITS
        start, earlier, _ = _action_block(index)
        actions.extend(_descending_ids(first_block + index, mask >> start))
        mask &= earlier
    return actions


@lru_cache(maxsize=128)
def _descending_region(first_block: int, bits: int) -> tuple[int, ...]:
    """Adjacent leaves often keep the same pattern across several blocks."""
    return tuple(_descending_blocks(bits, first_block))


def _action_ids(mask: int) -> list[int]:
    """List set bits in ascending order, skipping empty regions and blocks."""
    if mask.bit_length() <= _REGION_BITS:
        actions = _descending_blocks(mask, 0)
    else:
        actions = []
        while mask:
            first = (mask.bit_length() - 1) // _REGION_BITS * _REGION_BLOCKS
            start, earlier, _ = _action_block(first)
            actions.extend(_descending_region(first, mask >> start))
            mask &= earlier
    actions.reverse()
    return actions


_BYTE_RANKS = tuple(tuple(i for i in range(8) if byte & (1 << i)) for byte in range(256))


@lru_cache(maxsize=16)
def _rank_splits(levels: int) -> tuple[tuple[int, int], ...]:
    """Halve a power-of-two bit range down to one byte, high widths first."""
    widths = (1 << k for k in range(levels - 1, 2, -1))
    return tuple((width, (1 << width) - 1) for width in widths)


def _action_at_rank(actions: int, rank: int, count: int | None = None) -> int:
    """Select the zero-based rank among set bits, given their count if available."""
    if count is not None and rank == count - 1:
        return actions.bit_length() - 1
    if actions <= 255:
        return _BYTE_RANKS[actions][rank]
    if rank == 0:
        return (actions & -actions).bit_length() - 1

    # The smallest enclosing power of two fixes every split. Reuse masks
    # across plies without retaining positions, legal moves or RNG draws.
    levels = (actions.bit_length() - 1).bit_length()
    offset = 0
    for width, mask in _rank_splits(levels):
        if actions <= mask:
            continue
        low = actions & mask
        count = low.bit_count()
        if rank < count:
            if rank == count - 1:
                return offset + low.bit_length() - 1
            actions = low
        else:
            rank -= count
            offset += width
            actions >>= width
            if rank == 0:
                return offset + (actions & -actions).bit_length() - 1
    return offset + _BYTE_RANKS[actions][rank]


def _after_move(masks: _Placements, mover: int, occupied: int, effect: tuple) -> _Placements:
    """Update both players' options after a placement, without changing the board."""
    _, _, own, opponent, added = effect
    free, legal = masks[mover]
    other_free, other_legal = masks[1 - mover]
    # Only the first placement retires the start-square contacts.
    contacts = legal | added if occupied else added
    free &= own
    other_free &= opponent
    ours = (free, free & contacts)
    theirs = (other_free, other_free & other_legal)
    return (theirs, ours) if mover else (ours, theirs)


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
        self._last_moves: tuple[tuple, int, list[int]] | None = None
        # Only instances already using the rollout index update masks across moves.
        self._recent: dict[tuple, _Placements] | None = None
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

    def _placement_masks(self, state, player: int) -> tuple[int, int]:
        """Return blocked cells and the unobstructed required contacts."""
        own = state[player]
        width = self._board_size
        # Mask the edge columns so horizontal neighbors cannot wrap between rows.
        sides = ((own & ~self._left) >> 1) | ((own & ~self._right) << 1)
        blocked = own | state[1 - player] | sides | (own >> width) | (own << width)
        targets = ((sides >> width) | (sides << width)) if own else self._starts
        return blocked & self._board_mask, targets & self._board_mask & ~blocked

    def _legal_anchors(self, state, player: int) -> Iterator[tuple[int, int]]:
        """Yield (orientation, anchor mask) for each orientation with a legal placement."""
        blocked, targets = self._placement_masks(state, player)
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

    def _placement_sets(self, state, player: int) -> tuple[int, int]:
        """Return unblocked placements of available pieces and the subset with contact."""
        if self._recent:
            cached = self._recent.get(state[:4])
            if cached is not None:
                return cached[player]
        groups, pieces = _action_tables(self.config)
        blocked, targets = self._placement_masks(state, player)
        available = 0
        for piece in state[2 + player]:
            available |= pieces[piece]
        free = available & ~_covering_actions(groups, blocked)
        return free, free & _covering_actions(groups, targets)

    def prepare_rollouts(self):
        """Build shared placement effects, keeping the bounded transition cache private."""
        placements = _rollout_tables(self.config)
        if self._recent is None:
            self._recent = {}
        return placements

    def uniform_rollout(self, state, rng: Random):
        """Update legal placement sets locally until neither side can play."""
        if state[7]:
            return state
        placements = self.prepare_rollouts()
        masks = self._placement_sets(state, 0), self._placement_sets(state, 1)
        # The masks retire each piece immediately. We only need the two
        # immutable inventories once, when returning the terminal state.
        played: list[set[int]] = [set(), set()]
        board = list(state[:2])
        last_mono = list(state[4:6])
        mover = state[6]
        while legal := masks[mover][1]:
            count = legal.bit_count()
            rank = rng.choice(range(count))
            effect = placements[_action_at_rank(legal, rank, count)]
            masks = _after_move(masks, mover, board[mover], effect)
            piece, placement = effect[0], effect[1]
            board[mover] |= placement
            played[mover].add(piece)
            last_mono[mover] = piece == self._monomino
            if masks[1 - mover][1]:
                mover = 1 - mover
            # If both are blocked, retain the last mover, as in single-step play.

        a, b = state[2] - played[0], state[3] - played[1]
        return board[0], board[1], a, b, last_mono[0] and not a, last_mono[1] and not b, mover, True

    def has_legal_action(self, state, player: int) -> bool:
        """Use an updated mask or stop at the first playable orientation."""
        if self._recent:
            cached = self._recent.get(state[:4])
            if cached is not None:
                return bool(cached[player][1])
        return next(self._legal_anchors(state, player), None) is not None

    def legal_actions(self, state, player: int) -> list[int]:
        """Return sorted legal action ids for either player, independent of the mover."""
        # Search expands a leaf, then inference requests its legal logits. Keep
        # just that immutable state and a private list. Opening restrictions
        # are applied by the caller, so they never enter this cache.
        last = self._last_moves
        if last is not None and last[0] is state and last[1] == player:
            return last[2].copy()

        if self._board_size <= FULL_CONFIG.board_size:
            _, legal = self._placement_sets(state, player)
            actions = _action_ids(legal)
        else:
            # Avoid indexing the whole action space on larger custom boards.
            actions = []
            count = self._codec.num_orientations
            for orientation, anchors in self._legal_anchors(state, player):
                while anchors:
                    cell = anchors.bit_length() - 1
                    actions.append(cell * count + orientation)
                    anchors ^= 1 << cell
            actions.sort()
        self._last_moves = (state, player, actions)
        return actions.copy()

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
        parts = list(state)
        recent = self._recent
        if recent is not None:
            # Only occupancies and inventories determine the two players' options.
            # The adapter fills in turn and terminal flags after this call.
            key = state[:4]
            masks = recent.get(key)
            if masks is None:
                masks = self._placement_sets(state, 0), self._placement_sets(state, 1)
            effect = _rollout_tables(self.config)[action]
            mover = parts[6]
            updated = _after_move(masks, mover, parts[mover], effect)
            self._place_bits(parts, effect[0], effect[1])
            child = tuple(parts)
            if len(recent) + 2 > _RECENT_LIMIT:
                recent.clear()
            recent[key] = masks
            recent[child[:4]] = updated
            return child
        piece = self._codec.action_piece(action)
        placement = cells_to_bb(self._codec.action_cells(action), self._board_size)
        self._place_bits(parts, piece, placement)
        return tuple(parts)

    def _place_bits(self, parts: list, piece: int, placement: int) -> None:
        """Update a private state copy, leaving turn resolution to the caller."""
        player = parts[6]
        parts[player] |= placement
        inv = parts[2 + player] - {piece}
        parts[2 + player] = inv
        parts[4 + player] = piece == self._monomino and not inv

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
