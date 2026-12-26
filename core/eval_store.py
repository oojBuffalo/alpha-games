"""Durable per-cell eval record store (design doc §9; tasks/m4/005, subtasks 5.2/5.3).

Stdlib ``json`` only -- no torch, no ``games.*`` import. This module owns three
durable artifacts under ``<run_dir>/eval/``:

  * ``cells/<cell_id>.jsonl`` -- one append-only file per (candidate, rung, opponent)
    cell, single writer, header line first (constant-per-cell provenance) then one
    line per mirrored pair the §1 bootstrap resamples over. Byte-deterministic given
    its seeds: no wall-clock field appears anywhere in a cell file.
  * ``manifest.json`` -- the scheduled -> complete state machine over cell ids, plus
    every member version's full required cell-id set (registered atomically at
    scheduling time) and the *only* wall-clock fields this module writes
    (``scheduled_at`` / ``completed_at``), explicitly outside every determinism claim
    below.
  * The read side, :func:`load_snapshot` -- one atomic manifest read frozen into an
    immutable :class:`EvalSnapshot`: completed cells are immutable once complete, so a
    snapshot never races a live writer, and a partial cell is structurally invisible
    to it.

**Schema v2.** Full candidate-form IDs and the required ``cell_seed`` stamp replace
the legacy schema-v1 cell layout. Older records fail with ``SchemaVersionError``
before parsing their fields; they must be regenerated in a fresh eval store.

**Cell identity (bijective, filesystem-safe).** A cell is the triple
``(candidate_identity, opponent_identity)`` -- both full form-versioned identities.
The candidate includes its checkpoint version and
agent-form rung (5, 6, or 7) crossed with one opponent identity string (a frozen
network-free rung, or a rung-8 historical ``rung7-v1-<u>``). :func:`build_cell_id` /
:func:`parse_cell_id` canonicalize this into (and back out of) one filename-safe
string, so a changed sim budget or algorithm is a different opponent/candidate
identity string and therefore a different cell id -- it can never silently append
under an existing cell (review S3).

**Two independent drift checks, on purpose.** Every header stamps
``(protocol_version, protocol_fingerprint)`` freshly recomputed from
``core.eval_protocol`` at both write and resume time -- catches a *code*-level
convention change. It separately stamps a caller-supplied ``eval_config`` snapshot
(pairs-per-cell, S, the rung-8 rule as the caller's own config currently has them) --
catches a *caller config* drift (e.g. an edited ``configs/m4_eval.json``) that never
touched ``core.eval_protocol`` at all. :func:`open_cell_for_resume` asserts both,
raising the specific, differently-typed error so a caller can tell which one moved.
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import math
import os
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

from core.elo import Match
from core.eval_protocol import (
    PROTOCOL_VERSION,
    SCHEMA_VERSION,
    protocol_fingerprint,
)
from core.json_records import loads_unique
from core.runner import PairResult
from core.seeding import derive_seed

_EVAL_DIRNAME = "eval"
_CELLS_DIRNAME = "cells"
_MANIFEST_NAME = "manifest.json"

_STATUS_SCHEDULED = "scheduled"
_STATUS_COMPLETE = "complete"


class SchemaVersionError(Exception):
    """Raised when a stored header/manifest's ``schema_version`` is not understood.

    Never a warning and never a silent best-effort parse: an unrecognized shape means
    the fields that follow cannot be trusted to mean what this code thinks they mean.
    """


class ProtocolMismatchError(Exception):
    """Raised on resume when a stored header's protocol stamp disagrees with the
    current ``core.eval_protocol`` registry -- a code-level convention changed since
    this cell was opened. Distinct from :class:`ConfigMismatchError`: this fires even
    if the caller's own config snapshot is untouched.
    """


class ConfigMismatchError(Exception):
    """Raised on resume when a stored header's identity/config fields disagree with
    the caller's current values -- e.g. an edited eval config, a different run id, or
    a candidate checkpoint whose artifact fingerprint moved. Distinct from
    :class:`ProtocolMismatchError`: this can fire with the protocol registry
    unchanged.
    """


class ManifestError(Exception):
    """Raised on an illegal manifest transition (re-registering a member with a
    different required-cell set, completing a never-scheduled cell) or on a
    manifest/cell-file disagreement caught while building a snapshot (a cell the
    manifest marks complete whose file is missing, mismatched, or short of its
    pinned pair count).
    """


class CorruptedCellError(Exception):
    """Raised for invalid record fields or a complete line that fails to decode.

    A well-formed JSON number can still be an impossible pair score. Reject
    invalid records both before appending and when reopening durable evidence.

    Deliberately never conflated with an absent tail: only a file's *final* line
    lacking its trailing newline is a crash-torn write (plain binary file iteration
    guarantees no earlier line can lack one), so a line that already has its
    newline but still fails to parse is corruption sitting mid-stream, not a torn
    end -- silently truncating from there would also discard every subsequent,
    already-durable, possibly-valid line with no record that anything was lost.
    """


# ---------------------------------------------------------------------------------
# Cell identity: canonical, bijective, filesystem-safe.
# ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class CellId:
    """One (candidate, rung, opponent) evaluation cell -- the §1 resampling grain.

    Attributes:
        candidate_version: The candidate checkpoint's model-version ordinal.
        rung: The candidate's agent-form rung number (5, 6, or 7 in v1).
        opponent_id: The opponent agent's identity string -- one of the game's
            frozen network-free rungs (e.g. ``"random"``) or a historical rung-7
            form (``"rung7-v1-<u>"``, rung 8). Opaque to this module.
        form_version: Candidate algorithm/form revision, default 1.
        full_candidate_identity: Explicit identity, including search budget when
            applicable. Pass the actual built agent identity when scheduling.
    """

    candidate_version: int
    rung: int
    opponent_id: str
    form_version: int = 1
    full_candidate_identity: str | None = None

    def __post_init__(self) -> None:
        if self.full_candidate_identity is not None:
            version, rung, form = _candidate_parts(self.full_candidate_identity)
            if (version, rung) != (self.candidate_version, self.rung):
                raise ValueError("candidate identity disagrees with version/rung")
            object.__setattr__(self, "form_version", form)
            if self.full_candidate_identity == f"rung{rung}-v{form}-{version}":
                object.__setattr__(self, "full_candidate_identity", None)

    @property
    def candidate_identity(self) -> str:
        """The candidate's own form-versioned identity string (e.g. ``"rung7-v1-12"``).

        Matches ``core.eval_agents``' ``f"rung{form}-v1-{model_version}"`` naming
        exactly -- this is a read of that convention, not a second source of truth
        for it (a real caller always has the actual string on hand and should pass
        it explicitly to :func:`build_header` rather than relying on this).
        """
        return (
            self.full_candidate_identity
            or f"rung{self.rung}-v{self.form_version}-{self.candidate_version}"
        )

    def to_string(self) -> str:
        """Return this cell's canonical id string (see :func:`build_cell_id`)."""
        return build_cell_id(
            self.candidate_version,
            self.rung,
            self.opponent_id,
            candidate_identity=self.candidate_identity,
        )


def build_cell_id(
    candidate_version: int, rung: int, opponent_id: str, *, candidate_identity: str | None = None
) -> str:
    """Encode both full agent identities into a canonical filename-safe cell ID."""
    identity = candidate_identity or f"rung{rung}-v1-{candidate_version}"
    _candidate_parts(identity, candidate_version, rung)
    return f"{quote(identity, safe='')}|{quote(opponent_id, safe='')}"


def _candidate_parts(
    identity: str, version: int | None = None, rung: int | None = None
) -> tuple[int, int, int]:
    import re

    match = re.fullmatch(r"rung(-?\d+)-v(\d+)(?:-s\d+)?-(-?\d+)", identity)
    if match is None:
        raise ValueError(f"malformed candidate identity {identity!r}")
    parsed_rung, form, parsed_version = map(int, match.groups())
    if version is not None and (version, rung) != (parsed_version, parsed_rung):
        raise ValueError("candidate identity disagrees with version/rung")
    return parsed_version, parsed_rung, form


def parse_cell_id(cell_id: str) -> CellId:
    """Invert the canonical encoding of the full candidate/opponent identities."""
    parts = cell_id.split("|")
    if len(parts) != 2:
        raise ValueError(f"malformed cell id {cell_id!r}")
    candidate, opponent = map(unquote, parts)
    version, rung, form = _candidate_parts(candidate)
    bare = f"rung{rung}-v{form}-{version}"
    result = CellId(version, rung, opponent, form, candidate if candidate != bare else None)
    if result.to_string() != cell_id:
        raise ValueError(f"noncanonical cell id {cell_id!r}")
    return result


def eval_dir(run_dir: Path | str) -> Path:
    """Return the eval root under a run directory.

    Args:
        run_dir: The run's root directory.

    Returns:
        ``<run_dir>/eval``.
    """
    return Path(run_dir) / _EVAL_DIRNAME


def cells_dir(run_dir: Path | str) -> Path:
    """Return the per-cell file directory under a run directory.

    Args:
        run_dir: The run's root directory.

    Returns:
        ``<run_dir>/eval/cells``.
    """
    return eval_dir(run_dir) / _CELLS_DIRNAME


def cell_path(run_dir: Path | str, cell_id: str) -> Path:
    """Return the on-disk path for one cell's ``.jsonl`` file.

    Args:
        run_dir: The run's root directory.
        cell_id: A canonical cell id (see :func:`build_cell_id`).

    Returns:
        ``<run_dir>/eval/cells/<cell_id>.jsonl``.
    """
    return cells_dir(run_dir) / f"{cell_id}.jsonl"


def manifest_path(run_dir: Path | str) -> Path:
    """Return the cell manifest's path under a run directory.

    Args:
        run_dir: The run's root directory.

    Returns:
        ``<run_dir>/eval/manifest.json``.
    """
    return eval_dir(run_dir) / _MANIFEST_NAME


# ---------------------------------------------------------------------------------
# Cell header (constant-per-cell provenance; the file's first line).
# ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class CellHeader:
    """Constant-per-cell provenance -- a cell file's first line, written once.

    Never carries wall-clock (that lives in the manifest only, review S5): every
    field here is a pure function of the run/config/candidate that produced the
    cell, which is exactly what makes cell files byte-deterministic given their
    seeds.

    Attributes:
        schema_version: The on-disk record shape version
            (``core.eval_protocol.SCHEMA_VERSION`` at write time).
        protocol_version: ``core.eval_protocol.PROTOCOL_VERSION`` at write time.
        protocol_fingerprint: ``core.eval_protocol.protocol_fingerprint()`` at write
            time -- any covered-constant drift changes this and is caught loudly on
            resume (see :func:`open_cell_for_resume`).
        run_id: The watched production run's identity.
        cell_id: This cell's ``(candidate_version, rung, opponent_id)`` triple.
        candidate_identity: The candidate agent's full form-versioned identity
            string (e.g. ``"rung7-v1-12"``), supplied explicitly rather than
            re-derived so the header always reflects what the runner actually built.
        opponent_identity: The opponent agent's full identity string, likewise
            supplied explicitly (equal to ``cell_id.opponent_id`` by construction,
            carried here too so a reader never has to reconstruct it).
        eval_config: A caller-supplied, JSON-safe snapshot of the run's pinned eval
            values (pairs-per-cell, S, the rung-8 rule) -- see
            ``core.eval_protocol.eval_config_snapshot``. Compared structurally
            against the caller's *current* snapshot on resume; independent of
            ``protocol_fingerprint`` (see the module docstring).
        candidate_fingerprint: The candidate checkpoint's artifact fingerprint
            (``core.artifact_fingerprint.build_fingerprint``'s payload); opaque
            here, just round-tripped.
    """

    schema_version: int
    protocol_version: int
    protocol_fingerprint: str
    run_id: str
    cell_id: CellId
    candidate_identity: str
    opponent_identity: str
    eval_config: Mapping[str, Any]
    candidate_fingerprint: Mapping[str, Any]
    cell_seed: int

    def __post_init__(self) -> None:
        _candidate_parts(self.candidate_identity, self.cell_id.candidate_version, self.cell_id.rung)
        if self.candidate_identity != self.cell_id.candidate_identity:
            raise ConfigMismatchError("candidate identity disagrees with cell ID")
        if self.opponent_identity != self.cell_id.opponent_id:
            raise ConfigMismatchError("opponent identity disagrees with cell ID")

    def to_dict(self) -> dict[str, Any]:
        """Return this header as a flat, JSON-serializable dict."""
        return {
            "schema_version": self.schema_version,
            "protocol_version": self.protocol_version,
            "protocol_fingerprint": self.protocol_fingerprint,
            "run_id": self.run_id,
            "candidate_version": self.cell_id.candidate_version,
            "rung": self.cell_id.rung,
            "opponent_id": self.cell_id.opponent_id,
            "candidate_identity": self.candidate_identity,
            "opponent_identity": self.opponent_identity,
            "eval_config": dict(self.eval_config),
            "candidate_fingerprint": dict(self.candidate_fingerprint),
            "cell_seed": self.cell_seed,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CellHeader:
        """Reconstruct a header from :meth:`to_dict`'s output (or its JSON round-trip)."""
        _assert_known_schema_version(payload.get("schema_version"), context="cell header")
        for key in ("protocol_version", "candidate_version", "rung", "cell_seed"):
            if type(payload.get(key)) is not int:
                raise CorruptedCellError(f"cell header {key} must be an integer")
        for key in (
            "protocol_fingerprint",
            "run_id",
            "opponent_id",
            "candidate_identity",
            "opponent_identity",
        ):
            if not isinstance(payload.get(key), str):
                raise CorruptedCellError(f"cell header {key} must be a string")
        for key in ("eval_config", "candidate_fingerprint"):
            if not isinstance(payload.get(key), Mapping):
                raise CorruptedCellError(f"cell header {key} must be an object")
        for key in ("pairs_per_cell", "eval_sims", "rung8_lag_divisor", "rung8_earliest_version"):
            if key in payload["eval_config"] and type(payload["eval_config"][key]) is not int:
                raise CorruptedCellError(f"cell header eval_config.{key} must be an integer")
        candidate = payload["candidate_identity"]
        return cls(
            schema_version=payload["schema_version"],
            protocol_version=payload["protocol_version"],
            protocol_fingerprint=payload["protocol_fingerprint"],
            run_id=payload["run_id"],
            cell_id=CellId(
                candidate_version=payload["candidate_version"],
                rung=payload["rung"],
                opponent_id=payload["opponent_id"],
                form_version=_candidate_parts(candidate)[2],
                full_candidate_identity=candidate if "-s" in candidate else None,
            ),
            candidate_identity=candidate,
            opponent_identity=payload["opponent_identity"],
            eval_config=dict(payload["eval_config"]),
            candidate_fingerprint=dict(payload["candidate_fingerprint"]),
            cell_seed=payload["cell_seed"],
        )


def build_header(
    *,
    run_id: str,
    cell_id: CellId,
    candidate_identity: str,
    opponent_identity: str,
    eval_config: Mapping[str, Any],
    candidate_fingerprint: Mapping[str, Any],
    cell_seed: int,
) -> CellHeader:
    """Build a fresh :class:`CellHeader`, stamping the current protocol registry.

    Args:
        run_id: The watched production run's identity.
        cell_id: This cell's triple.
        candidate_identity: The candidate agent's full identity string.
        opponent_identity: The opponent agent's full identity string.
        eval_config: The caller's current pinned-eval-config snapshot (typically
            ``core.eval_protocol.eval_config_snapshot()``).
        candidate_fingerprint: The candidate checkpoint's artifact fingerprint.
        cell_seed: Seed used by play_pairs; checked against every stored pair seed.

    Returns:
        A header with ``schema_version``/``protocol_version``/``protocol_fingerprint``
        freshly read from ``core.eval_protocol``.
    """
    return CellHeader(
        schema_version=SCHEMA_VERSION,
        protocol_version=PROTOCOL_VERSION,
        protocol_fingerprint=protocol_fingerprint(),
        run_id=run_id,
        cell_id=cell_id,
        candidate_identity=candidate_identity,
        opponent_identity=opponent_identity,
        eval_config=dict(eval_config),
        candidate_fingerprint=dict(candidate_fingerprint),
        cell_seed=cell_seed,
    )


def _assert_known_schema_version(schema_version: int, *, context: str) -> None:
    """Raise :class:`SchemaVersionError` unless ``schema_version`` is understood."""
    if type(schema_version) is not int or schema_version != SCHEMA_VERSION:
        raise SchemaVersionError(
            f"{context}: unsupported schema_version {schema_version!r} "
            f"(this code understands schema_version {SCHEMA_VERSION!r} only)"
        )


# ---------------------------------------------------------------------------------
# Pair records.
# ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class GameRecordSnapshot:
    """The per-game fields a pair record stores (§1 opening-balance audit input).

    Attributes:
        plies: Number of actions applied from the initial state to terminal.
        opening: The game's first action.
    """

    plies: int
    opening: int

    def __post_init__(self) -> None:
        if type(self.plies) is not int or self.plies <= 0:
            raise CorruptedCellError("game plies must be a positive integer")
        if type(self.opening) is not int:
            raise CorruptedCellError("game opening must be an integer action id")

    def to_dict(self) -> dict[str, int]:
        """Return this snapshot as a flat, JSON-serializable dict."""
        return {"plies": self.plies, "opening": self.opening}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GameRecordSnapshot:
        """Reconstruct a snapshot from :meth:`to_dict`'s output (or its JSON round-trip)."""
        return cls(plies=payload["plies"], opening=payload["opening"])


@dataclass(frozen=True)
class PairRecord:
    """One mirrored pair's stored outcome -- the §1 bootstrap's resampling unit.

    Deliberately carries no ``score_b`` (implicit: ``2 - score_a``, review S5/D1
    scoring convention) and no wall-clock field.

    Attributes:
        pair_index: Absolute pair index within its cell.
        pair_seed: ``derive_seed(cell_seed, "pair", pair_index)`` -- recorded so a
            stored pair is independently re-derivable without replaying it.
        score_a: Agent A's score over both games of the pair (0-2; draws 0.5/game).
        games: The two games' ``{plies, opening}`` snapshots, seat 0 (A first) then
            seat 1 (seats swapped).
    """

    pair_index: int
    pair_seed: int
    score_a: float
    games: tuple[GameRecordSnapshot, GameRecordSnapshot]

    def __post_init__(self) -> None:
        if type(self.pair_index) is not int or type(self.pair_seed) is not int:
            raise CorruptedCellError("pair_index and pair_seed must be integers")
        # Each game contributes zero, half a point or one point.
        # Coercion would silently turn JSON booleans and strings into scores.
        if type(self.score_a) not in (int, float) or self.score_a not in (0, 0.5, 1, 1.5, 2):
            raise CorruptedCellError("score_a must be a half-point multiple from 0 to 2")
        if len(self.games) != 2:
            raise CorruptedCellError("a mirrored pair must contain exactly two games")

    def to_dict(self) -> dict[str, Any]:
        """Return this pair record as a flat, JSON-serializable dict."""
        return {
            "pair_index": self.pair_index,
            "pair_seed": self.pair_seed,
            "score_a": self.score_a,
            "games": [g.to_dict() for g in self.games],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PairRecord:
        """Reconstruct a pair record from :meth:`to_dict`'s output (or its JSON round-trip).

        Raises:
            ValueError: If ``payload["games"]`` does not have exactly 2 entries.
            CorruptedCellError: If the pair or game fields violate the record format.
        """
        games_payload = payload["games"]
        if len(games_payload) != 2:
            raise ValueError(f"pair record must carry exactly 2 games, got {len(games_payload)}")
        return cls(
            pair_index=payload["pair_index"],
            pair_seed=payload["pair_seed"],
            score_a=payload["score_a"],
            games=(
                GameRecordSnapshot.from_dict(games_payload[0]),
                GameRecordSnapshot.from_dict(games_payload[1]),
            ),
        )


def pair_result_to_record(result: PairResult) -> PairRecord:
    """Convert a runner :class:`~core.runner.PairResult` to a storable :class:`PairRecord`.

    Args:
        result: The mirrored-pair outcome from ``core.runner.play_pairs``.

    Returns:
        The equivalent :class:`PairRecord` (``score_b``/full utilities dropped --
        implicit and unneeded respectively, per the pinned pair-record schema).
    """
    fwd, rev = result.games
    return PairRecord(
        pair_index=result.pair_index,
        pair_seed=result.pair_seed,
        score_a=result.score_a,
        games=(
            GameRecordSnapshot(plies=fwd.plies, opening=fwd.opening),
            GameRecordSnapshot(plies=rev.plies, opening=rev.opening),
        ),
    )


def records_to_match(
    candidate_identity: str, opponent_identity: str, records: Sequence[PairRecord]
) -> Match:
    """Aggregate a cell's stored pair records into one ``core.elo.Match``.

    Mirrors ``core.elo.matches_from_pairs``'s aggregation exactly, over stored
    records instead of live ``PairResult``s, so every consumer (live match, or a
    replayed cell file) shares one aggregation rule.

    Args:
        candidate_identity: Ladder name of the candidate (agent "A" side).
        opponent_identity: Ladder name of the opponent (agent "B" side).
        records: The cell's pair records.

    Returns:
        ``(candidate_identity, opponent_identity, total_score_a, 2 * len(records))``.
    """
    total = sum(r.score_a for r in records)
    return (candidate_identity, opponent_identity, total, 2 * len(records))


# ---------------------------------------------------------------------------------
# Cell file I/O: append-only writer with torn-tail crash recovery.
# ---------------------------------------------------------------------------------


def _read_valid_lines(path: Path) -> tuple[list[dict[str, Any]], int]:
    with path.open("rb") as fh:
        return _decode_valid_lines(path, fh)


def _decode_valid_lines(path: Path, source: Iterable[bytes]) -> tuple[list[dict[str, Any]], int]:
    """Decode the complete UTF-8 objects and return the byte offset after them.

    A writer may discard an unterminated final fragment on restart. A bad
    complete line must stop recovery before truncation, even if the file
    also has a torn tail. Keep the decoded objects for schema validation
    so the same bytes cannot be interpreted differently on a second read.
    """
    lines: list[dict[str, Any]] = []
    consumed = 0
    for number, raw_line in enumerate(source, start=1):
        if not raw_line.endswith(b"\n"):
            break
        try:
            record = loads_unique(raw_line.decode("utf-8"))
            if not isinstance(record, dict):
                raise ValueError("expected a JSON object")
        except (ValueError, RecursionError) as exc:
            raise CorruptedCellError(
                f"{path}: line {number} is complete but invalid: {exc}"
            ) from exc
        lines.append(record)
        consumed += len(raw_line)
    return lines, consumed


def _decode_pairs(path: Path, lines: Sequence[dict[str, Any]]) -> list[PairRecord]:
    """Identify the bad line without losing the rest of the durable pair log."""
    records = []
    for number, line in enumerate(lines, start=2):  # The cell header is line 1.
        try:
            records.append(PairRecord.from_dict(line))
        except (CorruptedCellError, KeyError, TypeError, ValueError) as exc:
            raise CorruptedCellError(f"{path}:{number}: {exc}") from exc
    return records


def _truncate_torn_tail(path: Path) -> list[dict[str, Any]]:
    """Discard only the partial tail after all complete records decode."""
    lines, consumed = _read_valid_lines(path)
    if path.stat().st_size != consumed:
        with open(path, "r+b") as fh:
            fh.truncate(consumed)
            fh.flush()
            os.fsync(fh.fileno())
    return lines


def write_header(path: Path, header: CellHeader) -> None:
    """Create a brand-new cell file with ``header`` as its sole, first line.

    Args:
        path: The cell file to create; its parent directory is created if missing.
        header: The header to write.

    Raises:
        FileExistsError: If ``path`` already exists -- use :func:`open_cell_for_resume`
            (or :func:`open_cell_for_write`) for an existing cell.
    """
    _make_durable_dirs(path.parent)
    tmp = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with open(tmp, "x", encoding="utf-8") as fh:
            fh.write(json.dumps(header.to_dict(), sort_keys=True, separators=(",", ":")) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.link(tmp, path)  # atomic create, never overwrite a concurrent publication
        _fsync_directory(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def append_pair_record(path: Path, record: PairRecord) -> None:
    """Append the next seeded pair, refusing full or manifest-complete cells."""
    path = Path(path)
    with _store_lock(_path_lock(path)):
        _assert_writable(path)
        header, records = read_cell(path)
        _validate_records(header, [*records, record])
        line = json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":"))
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _make_durable_dirs(path: Path) -> None:
    """Ensure ``path`` exists and every store-owned directory entry on it is durable.

    ``mkdir`` alone does not make the new directory entry durable: until its
    *parent* is fsynced, a power loss can drop the directory (and every fsynced
    file inside it). Seeing a directory already exist is no proof it is durable --
    a concurrent initializer (or a predecessor that died) may have created it and
    not yet fsynced its parent. So every store-owned level (``eval/`` and
    ``eval/cells/``) has its parent fsynced on *every* call, existing or not, as
    does any other directory created here; only pre-existing directories outside
    the store (the run directory and above) are trusted as already durable.

    Args:
        path: The directory that must exist (durably) on return.
    """
    path = Path(path)
    chain: list[Path] = []
    probe = path
    while probe != probe.parent and (not probe.exists() or _is_store_owned_dir(probe)):
        chain.append(probe)
        probe = probe.parent
    for directory in reversed(chain):
        try:
            directory.mkdir()
        except FileExistsError:
            pass  # created earlier or by a concurrent writer; still persist the entry
        _fsync_directory(directory.parent)


def _is_store_owned_dir(path: Path) -> bool:
    """Return whether ``path`` is an ``eval/`` or ``eval/cells/`` store directory."""
    return path.name == _EVAL_DIRNAME or (
        path.name == _CELLS_DIRNAME and path.parent.name == _EVAL_DIRNAME
    )


@contextmanager
def _store_lock(path: Path):
    _make_durable_dirs(path.parent)
    with open(path, "a+b") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _path_lock(path: Path) -> Path:
    root = path.parent.parent if path.parent.name == "cells" else path.parent
    return root / ".manifest.lock"


def _assert_writable(path: Path) -> None:
    if path.parent.name == "cells" and path.parent.parent.name == "eval":
        if is_cell_complete(path.parent.parent.parent, path.stem):
            raise ManifestError(f"cell {path.stem} is complete and immutable")


def _validate_records(header: CellHeader, records: Sequence[PairRecord], *, full=False) -> None:
    count = header.eval_config.get("pairs_per_cell")
    if type(count) is not int or count <= 0:
        raise ManifestError("pairs_per_cell must be a positive integer")
    if len(records) > count or (full and len(records) != count):
        raise ManifestError(f"cell has {len(records)} records, expected {count}")
    for index, record in enumerate(records):
        if record.pair_index != index:
            raise CorruptedCellError(
                f"pair indices must be contiguous; got {record.pair_index} at {index}"
            )
        if record.pair_seed != derive_seed(header.cell_seed, "pair", index):
            raise ConfigMismatchError(f"pair {index} seed disagrees with cell seed")


def _assert_header_matches(stored: CellHeader, expected: CellHeader, path: Path) -> None:
    """Assert ``stored`` (from disk) agrees with ``expected`` (the caller's current
    view), raising the specific mismatch type so a caller can tell which moved.

    Args:
        stored: The header read back from ``path``.
        expected: The header the caller currently believes describes this cell.
        path: The cell file (for the error message only).

    Raises:
        ProtocolMismatchError: If ``protocol_version`` or ``protocol_fingerprint``
            differ -- a code-level convention changed. (``schema_version`` is
            checked separately, before this is ever called -- see
            :func:`open_cell_for_resume`.)
        ConfigMismatchError: If any other field differs -- a caller-side config or
            identity drift.
    """
    registry_fields = ("protocol_version", "protocol_fingerprint")
    mismatched_registry = [f for f in registry_fields if getattr(stored, f) != getattr(expected, f)]
    if mismatched_registry:
        raise ProtocolMismatchError(
            f"cell {path}: stored header disagrees with the current protocol registry "
            f"on {mismatched_registry}: stored="
            f"{ {f: getattr(stored, f) for f in mismatched_registry}!r}, current="
            f"{ {f: getattr(expected, f) for f in mismatched_registry}!r}"
        )
    other_fields = (
        "run_id",
        "cell_id",
        "candidate_identity",
        "opponent_identity",
        "eval_config",
        "candidate_fingerprint",
        "cell_seed",
    )
    mismatched = [f for f in other_fields if getattr(stored, f) != getattr(expected, f)]
    if mismatched:
        raise ConfigMismatchError(
            f"cell {path}: stored header disagrees with the current config on "
            f"{mismatched}: stored={ {f: getattr(stored, f) for f in mismatched}!r}, "
            f"current={ {f: getattr(expected, f) for f in mismatched}!r}"
        )


def _open_cell_for_resume(path: Path, expected_header: CellHeader) -> int:
    """Recover and validate an existing cell file, returning its next pair index.

    Truncates a crash-torn trailing partial line to whole lines first (so a
    resumed append can never land on the same physical line as a partial record),
    then asserts the stored header agrees with ``expected_header`` *before*
    returning anything -- the loud immutability guard (review S3): no append may
    follow a header that no longer describes the running config or protocol.

    Args:
        path: An existing cell file.
        expected_header: The header the caller currently expects this cell to
            carry (freshly built from its current run id, config, and the live
            ``core.eval_protocol`` registry).

    Returns:
        The next ``pair_index`` to write (``play_pairs(..., start_pair_index=...)``):
        one past the highest ``pair_index`` recorded, or ``0`` if only the header is
        present. A cell that already holds every pinned pair but is not yet marked
        complete in the manifest (a crash between the last append and
        :func:`complete_cell`) returns ``pairs_per_cell``: nothing is left to play,
        and the caller's next step is :func:`complete_cell`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        CorruptedCellError: If a newline-terminated line in ``path`` fails to
            decode/parse -- real corruption, distinct from (and never conflated
            with) a crash-torn tail; nothing is truncated in this case.
        SchemaVersionError: If the stored header's ``schema_version`` is unknown.
        ProtocolMismatchError: If the stored header's protocol stamp disagrees with
            the current registry.
        ConfigMismatchError: If the stored header's config/identity fields disagree
            with ``expected_header``'s.
        ValueError: If the file has no header line at all.
    """
    if not path.exists():
        raise FileNotFoundError(f"cell file does not exist: {path}")
    _assert_writable(path)
    lines = _truncate_torn_tail(path)
    if not lines:
        raise ValueError(f"cell file {path} has no header line")
    stored_header = CellHeader.from_dict(lines[0])
    _assert_known_schema_version(stored_header.schema_version, context=f"cell file {path}")
    _assert_header_matches(stored_header, expected_header, path)
    records = _decode_pairs(path, lines[1:])
    _validate_records(stored_header, records)
    # A full-but-not-yet-complete cell (crash between the final append and
    # complete_cell) returns pairs_per_cell so the caller plays nothing and goes
    # straight to complete_cell; appends past the count still fail in
    # _validate_records, and manifest-complete cells were refused above.
    return len(records)


def _open_cell_for_write(run_dir: Path | str, header: CellHeader) -> int:
    """Open ``header.cell_id``'s file for writing, creating or resuming it as needed.

    The single entry point a writer should call before appending pair records: a
    brand-new cell gets its header written; an existing one is validated and
    crash-recovered via :func:`open_cell_for_resume`.

    Args:
        run_dir: The run's root directory.
        header: The header this cell should carry (built fresh from the caller's
            current run id, config, and protocol registry).

    Returns:
        The next ``pair_index`` this cell should write.

    Raises:
        FileNotFoundError: If the cell file is removed out from under this call
            between the existence check above and the resume below (propagated
            from :func:`open_cell_for_resume`; not reachable absent that race).
        CorruptedCellError: If an existing cell file has a newline-terminated line
            that fails to decode/parse (propagated from :func:`open_cell_for_resume`).
        SchemaVersionError: If an existing cell's stored header carries an
            unrecognized ``schema_version`` (propagated from
            :func:`open_cell_for_resume`).
        ProtocolMismatchError: If an existing cell's stored header disagrees with
            the current ``core.eval_protocol`` registry (propagated from
            :func:`open_cell_for_resume`).
        ConfigMismatchError: If an existing cell's stored header disagrees with
            ``header``'s config/identity fields (propagated from
            :func:`open_cell_for_resume`).
        ValueError: If an existing cell file has no header line at all
            (propagated from :func:`open_cell_for_resume`).
    """
    path = cell_path(run_dir, header.cell_id.to_string())
    _assert_writable(path)
    if path.exists() and not _read_valid_lines(path)[0]:
        path.unlink()  # recover legacy empty/torn unpublished header under the lock
    if not path.exists():
        write_header(path, header)
        return 0
    return _open_cell_for_resume(path, header)


def read_cell(path: Path | str) -> tuple[CellHeader, list[PairRecord]]:
    """Read one cell file's header and every recorded pair.

    Args:
        path: The cell file to read.

    Returns:
        ``(header, records)`` in on-disk (pair-index) order.

    Raises:
        ValueError: If the file is empty.
        SchemaVersionError: If the header's ``schema_version`` is unknown.
        CorruptedCellError: If a pair contains an invalid score or game record.
    """
    path = Path(path)
    return _decode_cell(path, path.read_bytes())


def _decode_cell(path: Path, data: bytes) -> tuple[CellHeader, list[PairRecord]]:
    lines, consumed = _decode_valid_lines(path, io.BytesIO(data))
    if consumed != len(data):
        raise CorruptedCellError(f"cell {path} has a torn tail; resume before reading/appending")
    if not lines:
        raise ValueError(f"cell file {path} is empty (no header line)")
    header = CellHeader.from_dict(lines[0])
    _assert_known_schema_version(header.schema_version, context=f"cell file {path}")
    records = _decode_pairs(path, lines[1:])
    _validate_records(header, records)
    return header, records


# ---------------------------------------------------------------------------------
# Manifest: scheduled -> complete, temp-then-os.replace, wall-clock lives here only.
# ---------------------------------------------------------------------------------


def _empty_manifest() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "members": {}, "cells": {}}


@lru_cache(maxsize=1024)
def _manifest_cell_version(cid: str) -> int:
    """Reuse only the immutable ID decoding across per-pair manifest reads."""
    return parse_cell_id(cid).candidate_version


def _validate_manifest(payload: Mapping[str, Any]) -> None:
    """Check both views of the schedule before trusting a completion or a write.

    Registration creates a member and all its cell entries in one atomic update.
    Gaps between members are legal. A missing requirement inside a member could
    let an unfinished checkpoint enter the analysis prefix.
    """
    members, cells = payload.get("members"), payload.get("cells")
    if not isinstance(members, dict) or not isinstance(cells, dict):
        raise ManifestError("manifest requires members and cells objects")
    required: set[str] = set()
    for key, member in members.items():
        ids = member.get("required_cells") if isinstance(member, dict) else None
        if not isinstance(ids, list) or not ids:
            raise ManifestError(f"manifest member {key} needs a non-empty required_cells list")
        for cid in ids:
            if not isinstance(cid, str) or cid in required:
                raise ManifestError(f"manifest has an invalid or duplicate cell {cid!r}")
            try:
                version = _manifest_cell_version(cid)
            except ValueError as exc:
                raise ManifestError(f"manifest has an invalid cell {cid!r}") from exc
            if version < 1 or str(version) != key:
                raise ManifestError(f"manifest member {key} cannot own cell {cid}")
            required.add(cid)

    if required != cells.keys():
        cid = min(required ^ cells.keys())
        raise ManifestError(f"manifest schedule and cell table disagree on {cid}")
    for cid, cell in cells.items():
        if not isinstance(cell, dict) or "completed_at" not in cell:
            raise ManifestError(f"manifest cell {cid} lacks a completion record")
        status, when = cell.get("status"), cell["completed_at"]
        if status == _STATUS_SCHEDULED and when is None:
            continue
        if (
            status == _STATUS_COMPLETE
            and type(when) in (int, float)
            and -math.inf < when < math.inf
        ):
            continue
        raise ManifestError(f"manifest cell {cid} has invalid status or completion time")


def _read_manifest(run_dir: Path | str) -> dict[str, Any]:
    """Read the manifest, or a fresh empty one if it does not exist yet.

    Raises:
        SchemaVersionError: If an existing manifest's ``schema_version`` is unknown.
        ManifestError: If the stored schedule or completion state is inconsistent.
    """
    path = manifest_path(run_dir)
    if not path.exists():
        return _empty_manifest()
    try:
        payload = loads_unique(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ManifestError(f"invalid manifest {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ManifestError(f"manifest {path} must be an object")
    _assert_known_schema_version(payload.get("schema_version"), context=f"manifest {path}")
    _validate_manifest(payload)
    return payload


def _atomic_write_manifest(run_dir: Path | str, payload: dict[str, Any]) -> None:
    """Write the manifest atomically (temp-name-then-``os.replace``).

    A reader can never observe a partially-written manifest: it either doesn't
    exist yet, or exists complete (the same primitive ``core.checkpoint`` /
    ``core.replay_shard`` use for their own replaceable artifacts).
    """
    path = manifest_path(run_dir)
    _make_durable_dirs(path.parent)
    tmp_path = path.with_name(f"{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, sort_keys=True, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        _fsync_directory(path.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _persist_existing_manifest(run_dir: Path | str) -> None:
    """Make the manifest already on disk durable before an idempotent acknowledgement.

    An idempotent no-op reads state that a predecessor may have published with
    ``os.replace`` but died before fsyncing the directory entry (or that a failed
    ``_atomic_write_manifest`` left visible). Visibility is not durability: before a
    retry reports success it must persist the manifest bytes, the manifest's
    directory entry and every store-owned directory level itself.
    """
    path = manifest_path(run_dir)
    _make_durable_dirs(path.parent)
    _fsync_file(path)
    _fsync_directory(path.parent)


def _register_member(
    run_dir: Path | str, member_version: int, required_cell_ids: Sequence[str]
) -> list[str]:
    """Register ``member_version``'s full required cell-id set ("scheduled").

    Idempotent: re-registering the same member with an identical set (as a set --
    order and duplicates don't matter) is a no-op. Registering it again with a
    *different* set is a hard error -- a member's required-cell set must never
    change after scheduling, since :func:`load_snapshot`'s completeness check
    depends on it being fixed for the member's lifetime.

    Args:
        run_dir: The run's root directory.
        member_version: The checkpoint member version (>= 1; v0 is never a member).
        required_cell_ids: Every cell id this member must complete. Each must parse
            (via :func:`parse_cell_id`) to ``candidate_version == member_version``.

    Returns:
        The sorted ids still pending in this same manifest, after the durability barrier.

    Raises:
        ValueError: If the member is not a positive integer, the cell list is empty, or
            some id's parsed ``candidate_version`` does not match ``member_version``.
        ManifestError: If ``member_version`` is already registered with a different
            required-cell set.
    """
    if type(member_version) is not int or member_version < 1:
        raise ValueError(
            f"member_version must be an integer >= 1 (v0 is never a member), got {member_version}"
        )
    normalized = sorted(set(required_cell_ids))
    if not normalized:
        raise ValueError("required_cell_ids must be non-empty")
    for cid in normalized:
        parsed = parse_cell_id(cid)
        if parsed.candidate_version != member_version:
            raise ValueError(
                f"cell id {cid!r} belongs to candidate_version {parsed.candidate_version}, "
                f"not member_version {member_version}"
            )

    manifest = _read_manifest(run_dir)
    key = str(member_version)
    existing = manifest["members"].get(key)
    if existing is not None:
        if list(existing["required_cells"]) == normalized:
            # Idempotent no-op: identical re-registration -- but persist what we
            # acknowledge (the stored registration may not be durable yet).
            _persist_existing_manifest(run_dir)
            cells = manifest["cells"]
            return [cid for cid in normalized if cells[cid]["status"] != _STATUS_COMPLETE]
        raise ManifestError(
            f"member {member_version} is already registered with a different required-cell "
            f"set: stored={existing['required_cells']!r}, requested={normalized!r}"
        )

    _add_member(manifest, member_version, normalized)
    _atomic_write_manifest(run_dir, manifest)
    return normalized


def _add_member(manifest: dict[str, Any], version: int, required: list[str]) -> None:
    """Stage a new member and its cells together, without publishing them."""
    manifest["members"][str(version)] = {"required_cells": required}
    now = time.time()
    for cid in required:
        manifest["cells"][cid] = {
            "status": _STATUS_SCHEDULED,
            "scheduled_at": now,
            "completed_at": None,
        }


def _complete_cell(run_dir: Path | str, cell_id: str) -> None:
    """Mark ``cell_id`` complete ("scheduled" -> "complete").

    Idempotent and one-directional: completing an already-complete cell is a
    no-op (its original ``completed_at`` is preserved) -- a completed cell is
    never reopened.

    Args:
        run_dir: The run's root directory.
        cell_id: The cell to complete.

    Raises:
        ManifestError: If ``cell_id`` was never scheduled (registered via
            :func:`register_member`).
    """
    manifest = _read_manifest(run_dir)
    entry = manifest["cells"].get(cell_id)
    if entry is None:
        raise ManifestError(f"cell {cell_id} was never scheduled; cannot complete")
    if entry["status"] == _STATUS_COMPLETE:
        # Idempotent no-op (a completed cell is never reopened) -- but persist the
        # completion we acknowledge; a predecessor may have died before its
        # directory fsync. The cell bytes were fsynced before that manifest write.
        _persist_existing_manifest(run_dir)
        return
    path = cell_path(run_dir, cell_id)
    if not path.exists():
        raise ManifestError(f"cell {cell_id} file is missing")
    header, records = read_cell(path)
    if header.cell_id.to_string() != cell_id:
        raise ManifestError("header identity disagrees with filename")
    _validate_records(header, records, full=True)
    # Durability barrier: the records just validated may only be in the page cache
    # (a writer can die after flushing its final append but before that append's
    # fsync; recovery then sees no torn tail and never syncs). Persist the cell's
    # bytes and its directory entry before the manifest can call it complete.
    _fsync_file(path)
    _fsync_directory(path.parent)
    entry["status"] = _STATUS_COMPLETE
    entry["completed_at"] = time.time()
    _atomic_write_manifest(run_dir, manifest)


def is_cell_complete(run_dir: Path | str, cell_id: str) -> bool:
    """Return whether ``cell_id`` is marked complete in the manifest right now.

    Args:
        run_dir: The run's root directory.
        cell_id: The cell to check.

    Returns:
        ``False`` for a cell that was never scheduled at all.
    """
    manifest = _read_manifest(run_dir)
    entry = manifest["cells"].get(cell_id)
    return entry is not None and entry["status"] == _STATUS_COMPLETE


# ---------------------------------------------------------------------------------
# Snapshot reader: the one atomic, race-free analysis view.
# ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class CellEvidence:
    """Immutable inputs to the fit and eligibility check from one validated cell."""

    cell_id: CellId
    records: tuple[PairRecord, ...]
    eval_sims: int | None
    digest: str


@dataclass(frozen=True)
class EvalSnapshot:
    """One immutable analysis view of an eval run's manifest (design doc §9; P2.2).

    Frozen at :func:`load_snapshot` time from a single manifest read: completed
    cells are immutable once complete, so this never races a live writer, and a
    partial (merely "scheduled") cell is structurally absent from it.

    Attributes:
        run_dir: The run directory this snapshot was read from.
        member_prefix: The maximal contiguous member-version prefix ``1..k`` (0 if
            member 1 itself is unregistered or incomplete) whose full registered
            required-cell set is entirely within ``completed_cell_ids`` -- what a
            consumer needing "the complete K-set" gates on.
        completed_cell_ids: Every cell id complete anywhere in the manifest at read
            time, independent of ``member_prefix`` contiguity (a later member's
            cells may be complete even if an earlier one has a hole; per-checkpoint
            live reporting reads this set directly).
        evidence: Validated cells of the complete contiguous prefix, in sorted
            cell-id order. Fits use these records without reopening any files.
        evidence_cell_ids: IDs of those same cells.
        snapshot_fingerprint: sha256 over ``(schema_version, sorted prefix cell
            ids, each cell file's content hash, member_prefix)`` -- byte-stable
            while a writer appends to an incomplete cell (such cells are excluded by
            construction), changes when prefix evidence changes, and is
            invariant to every manifest wall-clock field.
    """

    run_dir: Path
    member_prefix: int
    completed_cell_ids: frozenset[str]
    evidence: tuple[CellEvidence, ...] = field(repr=False, compare=False)
    snapshot_fingerprint: str = field(init=False)
    evidence_cell_ids: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        # A shorter plateau window must also have its own fingerprint.
        hashes = {cell.cell_id.to_string(): cell.digest for cell in self.evidence}
        object.__setattr__(self, "evidence_cell_ids", frozenset(hashes))
        object.__setattr__(
            self, "snapshot_fingerprint", evidence_fingerprint(self.member_prefix, hashes)
        )


def _compute_member_prefix(members: Mapping[str, Any], completed: frozenset[str]) -> int:
    """Return the maximal contiguous complete member prefix starting at version 1."""
    prefix = 0
    version = 1
    while True:
        entry = members.get(str(version))
        if entry is None:
            break
        required = entry["required_cells"]
        if not all(cid in completed for cid in required):
            break
        prefix = version
        version += 1
    return prefix


def _assert_evidence_stamps_agree(headers: Sequence[CellHeader]) -> None:
    """Refuse a snapshot whose evidence cells mix protocol, run, or config stamps.

    Pin 10: evidence produced under different protocol fingerprints is never
    mixed. Every evidence-prefix cell must carry the *current* protocol registry
    stamp, and all of them must share one ``run_id``. The per-cell resume guard
    only compares a cell against its own writer; this is the cross-cell check on
    the single analysis read path.

    ``eval_config`` is deliberately *not* required to be uniform here: the store
    is count-agnostic (each cell is validated against its own header's
    ``pairs_per_cell``), and whether a cell's config is the production pin is an
    authority decision made by the verdict layer, not a storage invariant.

    Args:
        headers: The headers of the snapshot's evidence-prefix cells.

    Raises:
        ProtocolMismatchError: If any evidence cell's ``protocol_version`` or
            ``protocol_fingerprint`` differs from the current registry.
        ConfigMismatchError: If the evidence cells disagree on ``run_id``.
    """
    current = (PROTOCOL_VERSION, protocol_fingerprint())
    for header in headers:
        stamp = (header.protocol_version, header.protocol_fingerprint)
        if stamp != current:
            raise ProtocolMismatchError(
                f"evidence cell {header.cell_id.to_string()}: protocol stamp {stamp!r} "
                f"disagrees with the current registry {current!r}"
            )
    run_ids = sorted({header.run_id for header in headers})
    if len(run_ids) > 1:
        raise ConfigMismatchError(f"evidence cells disagree on run_id: {run_ids!r}")


def evidence_fingerprint(member_prefix: int, cell_hashes: Mapping[str, str]) -> str:
    """Hash the complete cells of exactly one contiguous prefix (pin 9)."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "cell_ids": sorted(cell_hashes),
        "cell_hashes": dict(cell_hashes),
        "member_prefix": member_prefix,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


_SnapshotCheck = Callable[[Mapping[str, Any], Mapping[str, CellHeader], Mapping[str, str]], None]


def load_snapshot(
    run_dir: Path | str,
    *,
    validate: _SnapshotCheck | None = None,
) -> EvalSnapshot:
    """Read the manifest once and freeze it into an immutable :class:`EvalSnapshot`.

    For every cell the manifest marks complete, this also opens its file to hash
    its bytes and to cross-check that the file actually backs the manifest's claim
    (its full form identity matches the cell id it is filed under, and it carries
    exactly the pinned pair count) -- a manifest/cell-file disagreement here is a
    corrupted store, not a race (completed cells never change), so it fails loudly
    rather than silently trusting the manifest.

    Args:
        run_dir: The run's root directory.
        validate: Optional analysis checks on the same registered members and
            completed headers and hashes, without a second manifest read.

    Returns:
        The frozen snapshot.

    Raises:
        SchemaVersionError: If the manifest's or a cell file's ``schema_version`` is
            unknown.
        ManifestError: If a cell the manifest marks complete is missing on disk, its
            header identity disagrees with its cell id, or its recorded pair count
            does not equal its own header's pinned ``pairs_per_cell``.
        ProtocolMismatchError: If an evidence-prefix cell carries a protocol stamp
            other than the current registry's.
        ConfigMismatchError: If evidence-prefix cells disagree on ``run_id``.
    """
    run_dir = Path(run_dir)
    return _snapshot_from_manifest(run_dir, _read_manifest(run_dir), validate)


def _snapshot_from_manifest(
    run_dir: Path, manifest: dict[str, Any], validate: _SnapshotCheck | None
) -> EvalSnapshot:
    members = manifest["members"]
    cells = manifest["cells"]

    completed_ids = sorted(
        cid for cid, entry in cells.items() if entry["status"] == _STATUS_COMPLETE
    )
    completed_frozen = frozenset(completed_ids)
    member_prefix = _compute_member_prefix(members, completed_frozen)
    evidence_ids = {
        cid
        for version in range(1, member_prefix + 1)
        for cid in members[str(version)]["required_cells"]
    }
    evidence = []
    cell_hashes: dict[str, str] = {}
    cell_headers: dict[str, CellHeader] = {}
    for cid in completed_ids:
        path = cell_path(run_dir, cid)
        try:
            data = path.read_bytes()
        except FileNotFoundError as exc:
            raise ManifestError(
                f"manifest marks cell {cid} complete but its file is missing: {path}"
            ) from exc
        header, records = _decode_cell(path, data)
        if (
            header.protocol_version != PROTOCOL_VERSION
            or header.protocol_fingerprint != protocol_fingerprint()
        ):
            raise ProtocolMismatchError(
                f"cell {cid}: stored protocol does not match current registry"
            )
        if header.cell_id != parse_cell_id(cid):
            raise ManifestError(f"cell {cid}: stored header identity disagrees with its filename")
        try:
            expected_pairs = header.eval_config["pairs_per_cell"]
        except KeyError:
            raise ManifestError(
                f"cell {cid}: stored eval_config snapshot has no 'pairs_per_cell' key — "
                "the header shape has drifted from the recorded schema"
            ) from None
        if len(records) != expected_pairs:
            raise ManifestError(
                f"manifest marks cell {cid} complete but it has {len(records)} recorded pairs, "
                f"not the pinned {expected_pairs}"
            )
        cell_hashes[cid] = hashlib.sha256(data).hexdigest()
        cell_headers[cid] = header
        if cid in evidence_ids:
            evidence.append(
                CellEvidence(
                    header.cell_id,
                    tuple(records),
                    header.eval_config.get("eval_sims"),
                    cell_hashes[cid],
                )
            )

    if validate is not None:
        validate(members, cell_headers, cell_hashes)
    _assert_evidence_stamps_agree([cell_headers[cid] for cid in sorted(evidence_ids)])
    return EvalSnapshot(
        run_dir=run_dir,
        member_prefix=member_prefix,
        completed_cell_ids=completed_frozen,
        evidence=tuple(evidence),
    )


def restore_published_prefix(
    run_dir: Path,
    count: int,
    *,
    required_cells: Callable[[int], list[str]],
    validate: _SnapshotCheck,
) -> None:
    """Verify a published watch and commit missing bookkeeping in a single replace.

    The caller holds the watch writer lock. Keep the store lock across the
    entire read, verification and replacement as well. Only a member absent
    altogether can have its schedule reconstructed. The caller's check must
    verify the ladder, provenance and fingerprint of the published prefix.
    """
    with _store_lock(eval_dir(run_dir) / ".manifest.lock"):
        manifest = _read_manifest(run_dir)
        recovered = []
        for version in range(1, count + 1):
            if str(version) not in manifest["members"]:
                _add_member(manifest, version, required_cells(version))
            for cid in manifest["members"][str(version)]["required_cells"]:
                if manifest["cells"][cid]["status"] != _STATUS_COMPLETE:
                    recovered.append(cid)

        if recovered:
            _validate_manifest(manifest)
            # As with complete_cell, make the files and their directory
            # entries durable before assigning any new completion time.
            for cid in recovered:
                try:
                    _fsync_file(cell_path(run_dir, cid))
                except FileNotFoundError as exc:
                    raise ValueError(f"missing previously published cell {cid}") from exc
            _fsync_directory(cells_dir(run_dir))
            now = time.time()
            for cid in recovered:
                manifest["cells"][cid].update(status=_STATUS_COMPLETE, completed_at=now)

        # Read, decode and hash each completed cell once, including the
        # proposed completions. Nothing staged is visible to a reader yet.
        _snapshot_from_manifest(run_dir, manifest, validate)
        if recovered:
            _atomic_write_manifest(run_dir, manifest)
        else:
            # A previous launch may have stopped after the replace but
            # before the directory sync. Persist it before monitoring.
            _persist_existing_manifest(run_dir)


def iter_cells(snapshot: EvalSnapshot) -> Iterator[Path]:
    """Yield paths for inspecting the prefix files currently on disk, in sorted cell-id order.

    For analysis of the captured bytes use ``snapshot.evidence``.

    Args:
        snapshot: A snapshot from :func:`load_snapshot`.

    Yields:
        Each completed cell's path (see :func:`read_cell` to parse one).
    """
    for cid in sorted(snapshot.evidence_cell_ids):
        yield cell_path(snapshot.run_dir, cid)


def open_cell_for_resume(path: Path, expected_header: CellHeader) -> int:
    """Lock, recover, and validate an unfinished cell; return the next pair index."""
    with _store_lock(_path_lock(Path(path))):
        return _open_cell_for_resume(Path(path), expected_header)


def open_cell_for_write(run_dir: Path | str, header: CellHeader) -> int:
    """Lock and create/resume an unfinished cell, recovering a legacy torn header."""
    with _store_lock(eval_dir(run_dir) / ".manifest.lock"):
        return _open_cell_for_write(run_dir, header)


def register_member(
    run_dir: Path | str, member_version: int, required_cell_ids: Sequence[str]
) -> None:
    """Register the full required set without requesting the pending work."""
    register_and_find_pending(run_dir, member_version, required_cell_ids)


def register_and_find_pending(
    run_dir: Path | str, member_version: int, required_cell_ids: Sequence[str]
) -> list[str]:
    """Register a member and return its sorted unfinished cells under one lock.

    The watch is the sole writer. Reuse the manifest read for this registration
    only. The next call validates the current schedule and status again.
    """
    with _store_lock(eval_dir(run_dir) / ".manifest.lock"):
        return _register_member(run_dir, member_version, required_cell_ids)


def complete_cell(run_dir: Path | str, cell_id: str) -> None:
    """Atomically freeze a scheduled cell after validating its exact seeded pair set."""
    with _store_lock(eval_dir(run_dir) / ".manifest.lock"):
        _complete_cell(run_dir, cell_id)
