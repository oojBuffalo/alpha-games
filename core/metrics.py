"""Per-process append-only epoch metrics files (design doc §12 M3, tasks/m3/011).

The naming/durability primitive every M3 process appends observability
records through -- **not** the full observability contract. Issue #62
(``tasks/m3/011-observability.md``) owns ``reduce_run``, the field-kind
taxonomy (``delta``/``gauge``/``total``) enforcement, and the
positions-evaluated counting wrapper; this module implements only the
generic writer/reader primitive that contract is built on top of, so #62 can
adopt it unchanged rather than re-deriving the file-naming convention.

**One writer per file, explicit reduction -- never a shared append target.**
Each process appends only its own ``<run_dir>/metrics/<proc>-<epoch>.jsonl``
(``proc`` e.g. ``"learner"``, ``"actor-<id>"``, ``"orchestrator"``; ``epoch``
increments on every (re)start of that process). Concurrent appends to one
shared file can interleave mid-write, and a restarted process resetting
cumulative counters under the same id would silently corrupt any sum a
reader computes over it -- per-process files plus epochs eliminate both by
construction: :class:`EpochMetricsWriter` picks the next unused epoch for
``proc`` by scanning ``run_dir/metrics/`` at construction time, so a fresh
instance (a process restart, by definition) always opens a brand-new file
rather than reopening a stale one.

**Records are flat JSON, newline-terminated lines, durable before the call
returns.** A line is either one record (:meth:`EpochMetricsWriter.append`) or
a JSON array of records written together as one group
(:meth:`EpochMetricsWriter.append_many`; :func:`parse_metrics_line` expands
either form). A line is readable only once its newline is on disk: a final
line without one is a write still in progress or cut short, and every reader
skips it. Each call writes its line and ``fsync``\\ s before returning --
not the temp-name-then-``os.replace`` whole-file pattern
``core.replay_shard``/``core.checkpoint`` use for *replaceable* artifacts,
because an append-only log is never replaced, only grown; the durability
property this module needs is "once ``append`` returns, the record survives
a crash," which a synced append gives directly. This is also what makes
"exactly one marker per version" provable across a crash at any point: a
caller that checks :func:`iter_epoch_records` for an already-appended record
before appending again (:mod:`core.learner`'s publish path) can never
duplicate one, because a record that was ever durably appended is always
visible to that check afterward, restart or not.

Every documented record carries a ``kind`` field naming what it is (e.g.
``"checkpoint_published"`` -- :mod:`core.learner`); a numeric metrics series
(games played, sims run, loss components, ...) is additionally one of
``delta`` (increment since the writer's previous flush), ``gauge`` (a
latest-value observation), or ``total`` (a coordinator-owned exact
cumulative) per the design-doc taxonomy -- issue #62 defines and enforces
that taxonomy for its own series; this module does not interpret record
contents at all, only their durable storage and retrieval.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

_METRICS_DIRNAME = "metrics"
_EPOCH_PATTERN = re.compile(r"^(?P<proc>.+)-(?P<epoch>\d+)\.jsonl$")


def metrics_dir(run_dir: Path | str) -> Path:
    """Return the metrics directory for one run.

    Args:
        run_dir: The run's root directory.

    Returns:
        ``run_dir / "metrics"``.
    """
    return Path(run_dir) / _METRICS_DIRNAME


def epoch_metrics_path(run_dir: Path | str, proc: str, epoch: int) -> Path:
    """Return one process epoch's file path.

    Args:
        run_dir: The run's root directory.
        proc: The process name, e.g. ``"learner"``.
        epoch: The epoch number (increments per process (re)start).

    Returns:
        ``run_dir / "metrics" / "<proc>-<epoch>.jsonl"``.
    """
    return metrics_dir(run_dir) / f"{proc}-{epoch}.jsonl"


def _existing_epochs(run_dir: Path | str, proc: str) -> list[int]:
    """Return every epoch number already on disk for ``proc``, unsorted.

    Args:
        run_dir: The run's root directory.
        proc: The process name.

    Returns:
        Epoch numbers found among ``<proc>-<digits>.jsonl`` filenames under
        ``run_dir/metrics/`` (empty if the directory does not exist yet, or
        no file matches).
    """
    directory = metrics_dir(run_dir)
    if not directory.exists():
        return []
    epochs = []
    for p in directory.iterdir():
        if not p.is_file():
            continue
        m = _EPOCH_PATTERN.match(p.name)
        if m is not None and m.group("proc") == proc:
            epochs.append(int(m.group("epoch")))
    return epochs


def next_epoch(run_dir: Path | str, proc: str) -> int:
    """Return the next unused epoch number for ``proc`` under ``run_dir``.

    Args:
        run_dir: The run's root directory.
        proc: The process name.

    Returns:
        ``0`` for a process that has never written under this ``run_dir``;
        otherwise one more than the highest epoch already on disk.
    """
    existing = _existing_epochs(run_dir, proc)
    return max(existing, default=-1) + 1


def list_procs(run_dir: Path | str) -> frozenset[str]:
    """Return every process name that has ever written epoch files under ``run_dir``.

    Discovers process identity purely from the ``<proc>-<epoch>.jsonl`` naming
    convention -- no hardcoded list of actor ids or process names. Used by
    issue #62's ``core.observability.reduce_run`` to enumerate every
    per-process file it must read without assuming how many actors a run had.

    Args:
        run_dir: The run's root directory.

    Returns:
        The distinct ``proc`` values found among filenames under
        ``run_dir/metrics/`` (empty if the directory does not exist yet).
    """
    directory = metrics_dir(run_dir)
    if not directory.exists():
        return frozenset()
    procs = set()
    for p in directory.iterdir():
        if not p.is_file():
            continue
        m = _EPOCH_PATTERN.match(p.name)
        if m is not None:
            procs.add(m.group("proc"))
    return frozenset(procs)


def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject JSON objects where the last value would silently hide an earlier one."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate field {key!r}")
        result[key] = value
    return result


def parse_metrics_line(line: str | bytes) -> list[dict[str, Any]]:
    """Parse one complete metrics line into its records.

    A line is either one record (:meth:`EpochMetricsWriter.append`) or a JSON
    array of records written as one group (:meth:`EpochMetricsWriter.append_many`).

    Args:
        line: One newline-free line of an epoch file.

    Returns:
        The line's records, in order.

    Raises:
        ValueError: For invalid JSON, duplicate fields or an invalid record shape.
    """
    parsed = json.loads(line, object_pairs_hook=unique_fields)
    records = parsed if isinstance(parsed, list) else [parsed]
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("expected a metric object or an array of metric objects")
    return records


def iter_epoch_records(run_dir: Path | str, proc: str) -> Iterator[dict[str, Any]]:
    """Yield every record ``proc`` has ever durably appended, across all epochs.

    Reads every ``<proc>-<epoch>.jsonl`` file under ``run_dir/metrics/`` in
    ascending epoch order, then in on-disk (append) order within each file --
    the full durable history of one process's records, spanning every
    restart. Used both by a resuming writer to check "has this already been
    recorded" before appending (avoiding a duplicate across a crash) and,
    eventually, by issue #62's reducer.

    Args:
        run_dir: The run's root directory.
        proc: The process name.

    A line holding a JSON array is one :meth:`EpochMetricsWriter.append_many`
    group and yields its records in order. A final line with no newline is an
    incomplete write (still in progress, or cut short) and is skipped.

    Yields:
        Each record, parsed from JSON, oldest first.
    """
    directory = metrics_dir(run_dir)
    if not directory.exists():
        return
    epoch_files = []
    for p in directory.iterdir():
        if not p.is_file():
            continue
        m = _EPOCH_PATTERN.match(p.name)
        if m is not None and m.group("proc") == proc:
            epoch_files.append((int(m.group("epoch")), p))
    for _, path in sorted(epoch_files):
        # The last split element is "" after a complete final line, or the
        # unterminated tail of an incomplete write: either way, not a record.
        for line in path.read_text().split("\n")[:-1]:
            if line.strip():
                yield from parse_metrics_line(line)


class EpochMetricsWriter:
    """Append-only writer for one process's current-epoch metrics file.

    Args:
        run_dir: The run's root directory. Created if missing.
        proc: This process's name (e.g. ``"learner"``); constant for the
            life of one writer instance.

    Attributes:
        epoch: This instance's epoch number (:func:`next_epoch` at
            construction time) -- a fresh instance is, by definition, a
            process (re)start, so it always claims a new epoch rather than
            reopening a prior one.
        path: This instance's epoch file path.
    """

    def __init__(self, run_dir: Path | str, proc: str) -> None:
        self.run_dir = Path(run_dir)
        self.proc = proc
        self.epoch = next_epoch(self.run_dir, proc)
        self.path = epoch_metrics_path(self.run_dir, proc, self.epoch)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Touch the file up front, empty, so a directory scan sees this
        # epoch exists even before the first record is appended.
        self.path.touch(exist_ok=True)

    def append(self, record: Mapping[str, Any]) -> None:
        """Append one record as a JSON line, durable before returning.

        A failed earlier append can leave an unterminated line at the end of
        the file; it is cut back to the last complete record first, so this
        record starts on its own line.

        Args:
            record: A flat, JSON-serializable mapping. Copied, not mutated.
        """
        self._write_line(json.dumps(dict(record), sort_keys=True))

    def append_many(self, records: Iterable[Mapping[str, Any]]) -> None:
        """Append several records as one line, durable before returning.

        The group is one JSON array on one line, so a reader sees all of it or
        none of it (records that are only meaningful together, such as one
        game's counters): :func:`iter_epoch_records` expands a complete array
        and ignores a final line with no newline -- what a short write, or a
        process killed during one, leaves behind, and what a concurrent reader
        sees mid-write.

        Args:
            records: Flat, JSON-serializable mappings. Copied, not mutated.

        Raises:
            OSError: If the write fails (the file is unchanged) or the
                ``fsync`` fails (the complete line stays, unsynced).
        """
        self._write_line(json.dumps([dict(record) for record in records], sort_keys=True))

    def _write_line(self, line: str) -> None:
        """Append one newline-terminated line, durable before returning.

        If the write fails part-way (a short write on a full disk or a
        file-size limit), the file is truncated back to its size before the
        call and the error re-raised, so no torn line is left behind. Once the
        complete line is written it is visible to readers and is kept: an
        ``fsync`` failure is re-raised without removing it. An unterminated
        tail whose own cut-back failed is cut first.

        Args:
            line: The line, without its newline.

        Raises:
            OSError: If the write fails (the file is unchanged) or the
                ``fsync`` fails (the complete line stays, unsynced).
        """
        self._drop_torn_tail()
        view = memoryview((line + "\n").encode("utf-8"))
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND)
        try:
            start = os.lseek(fd, 0, os.SEEK_END)
            try:
                while view:
                    view = view[os.write(fd, view) :]
            except BaseException:
                os.ftruncate(fd, start)
                raise
            # Not rolled back on failure: the complete line may already have
            # been read by an incremental reader (core.eval_run's metrics tail).
            os.fsync(fd)
        finally:
            os.close(fd)

    def _drop_torn_tail(self) -> None:
        """Truncate an unterminated last line a failed write could not cut back itself."""
        with open(self.path, "rb+") as fh:
            end = fh.seek(0, os.SEEK_END)
            if end == 0:
                return
            fh.seek(end - 1)
            if fh.read(1) == b"\n":
                return
            fh.seek(0)
            fh.truncate(fh.read().rfind(b"\n") + 1)
            fh.flush()
            os.fsync(fh.fileno())

    def sync(self) -> None:
        """Flush this epoch's file to stable storage (``fsync``).

        For a caller that found a record a failed append had written in
        full: the line is readable, but the failed ``fsync`` left it
        unconfirmed.
        """
        with open(self.path, "rb") as fh:
            os.fsync(fh.fileno())

    def last_record(self) -> dict[str, Any] | None:
        """Return the last record in this epoch's complete lines, or ``None``.

        For a caller retrying an append that raised: the record may have
        been written in full before the error (a failed ``fsync`` keeps the
        line), and if so it is the last complete line.

        Returns:
            The last record of the newline-terminated lines (an empty group
            holds none), or ``None`` if there is none.
        """
        for line in reversed(self.path.read_text(encoding="utf-8").split("\n")[:-1]):
            records = parse_metrics_line(line) if line.strip() else []
            if records:
                return records[-1]
        return None
