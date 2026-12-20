"""The M4 eval harness's own launch config, provenance, and scheduling arithmetic.

Design doc §9; tasks/m4/009 subtask 9.1 ("the config and correctness spine").
Joins ``core.runconfig``/``core.run_identity`` (the M2.5/M3 run-config
machinery) as the M4 harness's own launch-time layer, over the same
JSON-parse discipline and the same "no override, refuse and name the fields"
resume/relaunch pattern, but for a different kind of process: not a training
run, but a long-lived reader/player that watches one already-launched run
and appends to ``core.eval_store``'s per-cell record store.

This module owns eight things (the CLI face itself,
``scripts/run_eval.py``, is subtask 9.3):

* :class:`EvalConfig` -- one eval harness launch's full protocol, loaded from
  JSON with the same loud, eager validation ``core.runconfig.RunConfig`` uses.
* Launch provenance + the relaunch guard (:func:`write_eval_provenance`,
  :func:`resolve_eval_launch`) -- ``<run_dir>/eval/config.json`` records the
  config verbatim, stamped with the current ``(protocol_version,
  protocol_fingerprint)`` from ``core.eval_protocol``; a later relaunch
  refuses on any difference in either the config's own material fields or
  the protocol stamp, naming every offending field, with **no override
  flag** -- exactly ``core.run_identity``'s ``--resume`` discipline, applied
  to the eval namespace instead of the training run.
* Membership arithmetic (:func:`schedulable_versions`) -- the schedulable
  checkpoint versions are exactly ``1..K`` as their immutable
  ``ckpt-<version>.pt`` files appear; version 0, the rolling ``resume.pt``
  snapshot, and the ``latest`` pointer can never enter this set, structurally
  (``core.checkpoint.list_published_versions``' own glob never matches them).
* Cell-scheduling arithmetic (:func:`required_cell_ids`,
  :func:`cell_seed`) -- one member's full required cell-id set (forms x the
  game's declared network-free rungs, plus rung-8 historical matchups for
  form 7), and the per-cell seed each cell's games are played under.
* The watch/resume/catch-up loop itself (:func:`run_watch_loop`, subtask
  9.2) -- the single long-lived process that turns the arithmetic above into
  actual played games: poll the watched run for schedulable members, register
  each one's required cells in the task-5 manifest, and play every cell not
  yet complete (or resume a partial one at its next missing pair) through
  ``core.runner.play_pairs``, idempotently, across arbitrarily many kills and
  relaunches.
* The eval-lag observable (:func:`eval_lag`, subtask 9.2) -- how far behind
  the harness's own scoring is relative to the watched run's newest published
  member, for 9.3's reporting and the M5.5 liveness check (design doc §9 pin
  11).
* The report-hook seam and the feasibility bench (:func:`run_watch_loop`'s
  ``on_member_complete`` parameter, and :func:`bench_candidate` /
  :class:`BenchResult`; subtask 9.3, second pass P2.6) -- the plumbing
  ``scripts/run_eval.py`` needs and this module alone can supply without
  duplicating any of the arithmetic/cache machinery above: a callback fired
  once per complete member per invocation, retrying failures on later polls,
  so a caller regenerates the §1 report artifacts with zero manual steps, and a
  read-and-measure-only mode that plays a small pair count against the
  newest published member at the configured production budget to report
  real seconds/game, games/hour, and the projected per-checkpoint cost
  against the watched run's own publish cadence -- the task 1 pin 11
  feasibility number, measured rather than asserted.
* Harness execution (:class:`EvalExecution`; design doc §9 "Harness
  execution") -- how many spawned pair workers play at once and at how
  many torch intra-op threads each, for both the watch loop and the bench.
  Never material: every pair's seeds are pure functions of the cell id and
  pair index, the parent stays the sole eval-namespace writer and appends
  each cell in ascending pair order, so a cell file is byte-identical to
  the serial loop's. Each launch records its execution
  (``eval/execution.json``), and the pin-11 A/B's ON arm must match it.

**Game-generic by construction:** this module never imports ``games.*`` and
never names a game-specific agent or balancer. Every function that needs a
game's ladder takes a :class:`core.eval_profile.EvalProfile` as a plain
argument, resolved by the caller (the script layer, via ``games.registry`` --
mirroring exactly how ``games.registry.build_game_factory`` resolves a
``Game`` for ``core.ipc.launch_run`` without ``core/`` ever importing
``games/``).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
import multiprocessing
import os
import queue
import re
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial, wraps
from pathlib import Path
from typing import Any

import torch

from core.artifact_fingerprint import build_fingerprint
from core.checkpoint import list_published_versions, published_checkpoint_path
from core.eval_agents import (
    NetworkPolicyAgent,
    SearchAgent,
    SearchForm,
    _validate_search_budget,
    historical_opponent_factory,
    historical_opponents,
    load_eval_network,
    load_frozen_batch,
)
from core.eval_artifacts import (
    eval_schedule_path,
    load_analysis_snapshot,
    published_eval_prefix,
    report_matches_snapshot,
    require_recorded_eval_config,
)
from core.eval_dispatch import EvalWorkerError, Exchange, GroupedPairPool, Play
from core.eval_inference import LeafCodec
from core.eval_profile import EvalProfile
from core.eval_protocol import (
    EVAL_SIMS,
    LIVENESS_BREACH_CONSECUTIVE,
    LIVENESS_MAX_LAG,
    LIVENESS_MAX_THROUGHPUT_DEGRADATION,
    LIVENESS_OBSERVATION_RULE_VERSION,
    PAIRS_PER_CELL,
    PROTOCOL_VERSION,
    RUNG8_EARLIEST_VERSION,
    RUNG8_LAG_DIVISOR,
    protocol_fingerprint,
)
from core.eval_search import GroupedEvaluator
from core.eval_stats import _validate_admissible_B, bootstrap_seed, elo_curve_path, verdict_path
from core.eval_store import (
    CellHeader,
    CellId,
    PairRecord,
    _read_manifest,
    append_pair_record,
    build_cell_id,
    build_header,
    cell_path,
    complete_cell,
    eval_dir,
    evidence_fingerprint,
    is_cell_complete,
    load_snapshot,
    open_cell_for_write,
    pair_result_to_record,
    parse_cell_id,
    read_cell,
    register_member,
)
from core.game import Game
from core.json_records import loads_unique
from core.mcts import Evaluator
from core.metrics import _EPOCH_PATTERN, list_procs, metrics_dir, parse_metrics_line
from core.observability import (
    CHECKPOINT_PUBLISHED_KIND,
    KIND_DELTA,
    SERIES_GAMES_COMPLETED,
    publication_identity,
)
from core.replay_shard import _atomic_write_json
from core.run_identity import (
    compute_document_hash,
    read_run_record,
    read_stored_config,
    read_stored_config_document,
)
from core.runconfig import _check_keys, _int, _non_empty, _positive, _str
from core.runner import AgentFactory, play_pairs
from core.seeding import PURPOSE_EVAL, derive_seed

# --- EvalConfig ----------------------------------------------------------------

#: This module's own config schema version. A mismatch is rejected at parse
#: time (``EvalConfig.__post_init__``), before any other field is even read --
#: mirrors ``core.run_identity.LAUNCH_SCHEMA_VERSION``'s role exactly.
EVAL_CONFIG_SCHEMA_VERSION = 1

#: The only checkpoint-parameterized agent forms this harness's ladder ever
#: names (design doc §9's cell semantics) -- ``core.eval_agents``' own
#: constructors (``rung5_agent_factory``, ``rung_search_agent_factory``) are
#: the sole source of agents at these ids, so a ``forms`` value outside this
#: set names an agent nothing in the codebase can ever build.
VALID_FORMS = (5, 6, 7)

_EVAL_CONFIG_KEYS = (
    "run_dir",
    "pairs_per_cell",
    "eval_sims",
    "rung8_lag_divisor",
    "rung8_earliest_version",
    "forms",
    "eval_seed",
    "device",
    "bootstrap_b",
    "schema_version",
)


def _int_tuple(raw: Mapping[str, Any], key: str, where: str) -> tuple[int, ...]:
    """Read a JSON array of ints as a tuple (the ``forms`` field's shape).

    Args:
        raw: The config object.
        key: Key to read.
        where: Dotted path of the object, for error messages.

    Returns:
        The array's values, in file order, as a tuple of ``int``.

    Raises:
        TypeError: If the value is not a JSON array, or any element is not an
            ``int`` (``bool`` rejected, matching ``core.runconfig._int``'s own
            rule: a flag is never an integer field).
    """
    value = raw[key]
    if not isinstance(value, list):
        raise TypeError(f"{where}.{key}: expected an array, got {type(value).__name__}")
    out: list[int] = []
    for i, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError(f"{where}.{key}[{i}]: expected an int, got {type(item).__name__}")
        out.append(item)
    return tuple(out)


@dataclass(frozen=True)
class EvalConfig:
    """One eval harness launch's full, pre-registered protocol (design doc §9).

    Mirrors ``core.runconfig.RunConfig``'s JSON-parse discipline exactly:
    ``__post_init__`` enforces every range/coherence rule a config built
    directly in Python is checked against too, so :func:`load_eval_config`
    and a hand-built instance are validated identically.

    Every field below except ``run_dir``/``schema_version`` is "material" for
    the relaunch guard (:func:`resolve_eval_launch`) -- there is no
    non-material carve-out here the way
    ``core.run_identity.FIELD_CLASSIFICATION`` has for the training run's
    paths and poll cadences, because nothing left in this config is a mere
    path or cadence: every one of these values changes which games get
    played or how they are scored.

    Attributes:
        run_dir: The watched production run's root directory --
            ``core.run_identity`` provenance lives there (``config.json``,
            ``run_record.json``), and this harness's own artifacts live under
            its ``eval/`` subdirectory (``core.eval_store.eval_dir``).
        pairs_per_cell: Mirrored pairs per (candidate, rung, opponent) cell.
            Pinned production value: ``core.eval_protocol.PAIRS_PER_CELL``.
        eval_sims: The rung 6/7 eval search-form simulation budget *S*.
            Pinned production value: ``core.eval_protocol.EVAL_SIMS``.
        rung8_lag_divisor: The rung-8 historical-opponent rule's lag divisor
            (``core.eval_agents.historical_opponents``' ``ceil(K / this)``
            term). Pinned production value:
            ``core.eval_protocol.RUNG8_LAG_DIVISOR``.
        rung8_earliest_version: The rung-8 rule's always-included earliest
            opponent version. Pinned production value:
            ``core.eval_protocol.RUNG8_EARLIEST_VERSION``.
        forms: The checkpoint-parameterized agent forms to instantiate per
            member -- a deduplicated subset of :data:`VALID_FORMS` that always
            includes form 7 (:data:`RUNG8_CANDIDATE_FORM`, whose curve is the
            §1 report), normalized ascending by :meth:`__post_init__`.
            Production plays all three: ``(5, 6, 7)``; a reduced set such as
            ``(7,)`` stays provisional (:attr:`production_schedule`).
        eval_seed: The harness's own root seed, deliberately independent of
            the watched run's ``run_seed`` (the M2.5
            ``core.runconfig.EvaluationConfig.eval_seed`` precedent), so the
            evaluation evidence is never coupled to how training happened to
            be seeded. Every per-cell seed derives from this one value
            (:func:`cell_seed`).
        device: Torch device string for eval inference. ``"cuda"`` in
            production (design doc §9 "Harness execution": the serial CPU
            harness measured ~20x short of the publish cadence), gated by
            pin 11's A/B on the GPU it shares with the learner; ``"cpu"``
            remains valid (tests, and the fallback should that A/B breach).
        bootstrap_b: The task-7 bootstrap replicate count *B*. Must be
            admissible under the pinned order-statistic rank rule
            (``B % 40 == 39`` -- see ``core.eval_stats._validate_admissible_B``).
            Pinned production value:
            ``core.eval_protocol.BOOTSTRAP_B_PRODUCTION`` (1,999).
        schema_version: This config's own schema version
            (:data:`EVAL_CONFIG_SCHEMA_VERSION`).
    """

    run_dir: str
    pairs_per_cell: int
    eval_sims: int
    rung8_lag_divisor: int
    rung8_earliest_version: int
    forms: tuple[int, ...]
    eval_seed: int
    device: str
    bootstrap_b: int
    schema_version: int = EVAL_CONFIG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Validate every scalar and normalize ``forms`` to a sorted tuple.

        Raises:
            ValueError: If ``run_dir``/``device`` is blank; any of
                ``pairs_per_cell``/``eval_sims``/``rung8_lag_divisor``/
                ``rung8_earliest_version`` is not positive; ``forms`` is
                empty, contains a duplicate, names a form outside
                :data:`VALID_FORMS`, or omits form 7; ``eval_sims`` is not a
                valid search budget; ``bootstrap_b`` is not admissible; or
                ``schema_version`` disagrees with
                :data:`EVAL_CONFIG_SCHEMA_VERSION`.
            TypeError: If ``forms`` is not a sequence of ``int``.
        """
        _non_empty(self.run_dir, "run_dir")
        _positive(self.pairs_per_cell, "pairs_per_cell")
        _positive(self.eval_sims, "eval_sims")
        _positive(self.rung8_lag_divisor, "rung8_lag_divisor")
        _positive(self.rung8_earliest_version, "rung8_earliest_version")
        _non_empty(self.device, "device")

        if any(isinstance(f, bool) or not isinstance(f, int) for f in self.forms):
            raise TypeError(f"forms must be a sequence of int, got {self.forms!r}")
        if not self.forms:
            raise ValueError("forms must be non-empty")
        if len(set(self.forms)) != len(self.forms):
            raise ValueError(f"forms must not contain duplicates, got {tuple(self.forms)!r}")
        unknown_forms = sorted(set(self.forms) - set(VALID_FORMS))
        if unknown_forms:
            raise ValueError(
                f"forms contains unrecognized form id(s) {unknown_forms}; "
                f"the only defined agent forms are {list(VALID_FORMS)}"
            )
        if RUNG8_CANDIDATE_FORM not in self.forms:
            raise ValueError(
                f"forms must include form {RUNG8_CANDIDATE_FORM}, got {tuple(self.forms)!r}: "
                "the §1 report (elo_curve.json/verdict.json, delta_hat) is the rung-7 "
                "form's checkpoint curve, so a form set without it can never be reported"
            )
        object.__setattr__(self, "forms", tuple(sorted(self.forms)))
        _validate_search_budget(self.eval_sims)

        _validate_admissible_B(self.bootstrap_b)

        if self.schema_version != EVAL_CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"eval config schema_version mismatch: stored={self.schema_version!r} "
                f"live={EVAL_CONFIG_SCHEMA_VERSION!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return this config as a flat, JSON-serializable dict."""
        return {
            "run_dir": self.run_dir,
            "pairs_per_cell": self.pairs_per_cell,
            "eval_sims": self.eval_sims,
            "rung8_lag_divisor": self.rung8_lag_divisor,
            "rung8_earliest_version": self.rung8_earliest_version,
            "forms": list(self.forms),
            "eval_seed": self.eval_seed,
            "device": self.device,
            "bootstrap_b": self.bootstrap_b,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EvalConfig:
        """Build an :class:`EvalConfig` from a parsed JSON object.

        Args:
            raw: The parsed config object. ``_``-prefixed keys (``_doc`` and
                friends) are documentation and are ignored, never rejected.

        Returns:
            The validated, frozen config.

        Raises:
            ValueError: On unknown/missing keys or any range/coherence
                violation (see :meth:`__post_init__`).
            TypeError: On a wrong value type.
        """
        if not isinstance(raw, Mapping):
            raise TypeError(f"eval config: expected an object, got {type(raw).__name__}")
        where = "eval config"
        _check_keys(raw, _EVAL_CONFIG_KEYS, where)
        return cls(
            run_dir=_str(raw, "run_dir", where),
            pairs_per_cell=_int(raw, "pairs_per_cell", where),
            eval_sims=_int(raw, "eval_sims", where),
            rung8_lag_divisor=_int(raw, "rung8_lag_divisor", where),
            rung8_earliest_version=_int(raw, "rung8_earliest_version", where),
            forms=_int_tuple(raw, "forms", where),
            eval_seed=_int(raw, "eval_seed", where),
            device=_str(raw, "device", where),
            bootstrap_b=_int(raw, "bootstrap_b", where),
            schema_version=_int(raw, "schema_version", where),
        )

    @property
    def production_schedule(self) -> bool:
        """Whether this config schedules the complete production evidence set.

        All three forms (§9 pin 2), the pinned rung-8 rule (pin 5), and the
        pinned pairs-per-cell / ``S`` (pins 1/4). Only such a schedule may
        back an authoritative verdict; a reduced one (e.g. ``forms=(7,)``)
        registers a smaller required set per member, so its "complete K-set"
        is not the production one and its verdict stays provisional.
        """
        return (
            self.forms == VALID_FORMS
            and self.rung8_lag_divisor == RUNG8_LAG_DIVISOR
            and self.rung8_earliest_version == RUNG8_EARLIEST_VERSION
            and self.pairs_per_cell == PAIRS_PER_CELL
            and self.eval_sims == EVAL_SIMS
        )

    def as_eval_config_snapshot(self) -> dict[str, int]:
        """Return this config's pinned-value subset, for a cell header stamp.

        Matches ``core.eval_protocol.eval_config_snapshot()``'s shape
        exactly, but built from *this config's own* fields rather than from
        the module's live constants -- the mirror
        ``core.eval_store.CellHeader.eval_config`` is meant to catch: a
        resumed cell's stored snapshot is compared against the caller's
        *current* config, independently of whether ``core.eval_protocol``'s
        own constants ever changed at all.

        Returns:
            ``{"pairs_per_cell", "eval_sims", "rung8_lag_divisor",
            "rung8_earliest_version"}`` read off this config.
        """
        return {
            "pairs_per_cell": self.pairs_per_cell,
            "eval_sims": self.eval_sims,
            "rung8_lag_divisor": self.rung8_lag_divisor,
            "rung8_earliest_version": self.rung8_earliest_version,
        }


def load_eval_config(path: Path | str) -> EvalConfig:
    """Load and validate an eval config from a JSON file.

    Args:
        path: Path to the JSON file (e.g. ``configs/m4_eval.json``).

    Returns:
        The validated, frozen :class:`EvalConfig`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
        ValueError: If any key is unknown/missing or any value is out of
            range.
        TypeError: If the document is not an object, or a value has the
            wrong JSON type.
    """
    return EvalConfig.from_dict(loads_unique(Path(path).read_text(encoding="utf-8")))


# --- launch provenance -----------------------------------------------------------

_EVAL_CONFIG_FILENAME = "config.json"
_PROVENANCE_ONLY_KEYS = ("protocol_version", "protocol_fingerprint")


@dataclass(frozen=True)
class StoredEvalConfig:
    """An :class:`EvalConfig` plus the protocol stamp recorded at first launch.

    The exact shape ``<run_dir>/eval/config.json`` is written and read as:
    the launch config's own fields, verbatim, plus the two values that let
    :func:`resolve_eval_launch` catch a code-level convention drift touching
    no :class:`EvalConfig` field at all -- mirrors
    ``core.eval_store.CellHeader``'s own "two independent drift checks"
    design (that module's docstring), one level up, at the whole-launch
    grain instead of the per-cell one.

    Attributes:
        config: The recorded launch config.
        protocol_version: ``core.eval_protocol.PROTOCOL_VERSION`` at launch time.
        protocol_fingerprint: ``core.eval_protocol.protocol_fingerprint()`` at
            launch time.
    """

    config: EvalConfig
    protocol_version: int
    protocol_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        """Return the flat, JSON-shaped dict this record round-trips through."""
        payload = dict(self.config.to_dict())
        payload["protocol_version"] = self.protocol_version
        payload["protocol_fingerprint"] = self.protocol_fingerprint
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> StoredEvalConfig:
        """Build a :class:`StoredEvalConfig` from a parsed JSON object.

        Args:
            raw: The parsed ``eval/config.json`` content.

        Returns:
            The reconstructed record.

        Raises:
            ValueError: If a provenance-only key is missing, or (via
                :meth:`EvalConfig.from_dict`) the embedded config has
                unknown/missing keys or an out-of-range value.
            TypeError: On a wrong value type, from either layer.
        """
        if not isinstance(raw, Mapping):
            raise TypeError(f"stored eval config: expected an object, got {type(raw).__name__}")
        present = {k for k in raw if not k.startswith("_")}
        missing = sorted(set(_PROVENANCE_ONLY_KEYS) - present)
        if missing:
            raise ValueError(f"stored eval config: missing provenance key(s) {missing}")
        inner_raw = {
            k: v for k, v in raw.items() if k.startswith("_") or k not in _PROVENANCE_ONLY_KEYS
        }
        config = EvalConfig.from_dict(inner_raw)
        where = "stored eval config"
        return cls(
            config=config,
            protocol_version=_int(raw, "protocol_version", where),
            protocol_fingerprint=_str(raw, "protocol_fingerprint", where),
        )


def eval_config_path(run_dir: Path | str) -> Path:
    """Return this harness's own provenance file path.

    Args:
        run_dir: The watched run's root directory.

    Returns:
        ``core.eval_store.eval_dir(run_dir) / "config.json"``.
    """
    return eval_dir(run_dir) / _EVAL_CONFIG_FILENAME


def write_eval_provenance(run_dir: Path | str, config: EvalConfig) -> StoredEvalConfig:
    """Durably write this harness's provenance file, stamping the live protocol.

    Called exactly once per eval namespace, at first launch only -- never on
    a later relaunch, which must never mutate the recorded config (mirrors
    ``core.run_identity.write_provenance``'s own rule for the training run).

    Args:
        run_dir: The watched run's root directory (``eval/`` created if
            missing).
        config: The config to record verbatim.

    Returns:
        The stamped record actually written.
    """
    stored = StoredEvalConfig(
        config=config,
        protocol_version=PROTOCOL_VERSION,
        protocol_fingerprint=protocol_fingerprint(),
    )
    path = eval_config_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(path, stored.to_dict())
    return stored


def read_eval_provenance(run_dir: Path | str) -> StoredEvalConfig:
    """Read this harness's recorded ``eval/config.json``.

    Args:
        run_dir: The watched run's root directory.

    Returns:
        The stored record.

    Raises:
        FileNotFoundError: If no ``eval/config.json`` exists at ``run_dir``.
    """
    path = eval_config_path(run_dir)
    return StoredEvalConfig.from_dict(loads_unique(path.read_text(encoding="utf-8")))


# --- relaunch guard: no override, refuse and name every differing field --------

#: Exactly the fields the design doc's relaunch guard names as material
#: (task 9's "Details": pairs-per-cell, S, forms, the rung-8 rule, eval_seed,
#: device, B). ``run_dir`` identifies *which* stored config this is being
#: compared against rather than a value that can itself drift within one
#: comparison, and ``schema_version`` a mismatch there is already rejected
#: earlier, at parse time, by :meth:`EvalConfig.__post_init__` -- neither is
#: compared here.
_MATERIAL_FIELDS = (
    "pairs_per_cell",
    "eval_sims",
    "rung8_lag_divisor",
    "rung8_earliest_version",
    "forms",
    "eval_seed",
    "device",
    "bootstrap_b",
)


class EvalRelaunchRefusedError(ValueError):
    """Raised by :func:`resolve_eval_launch` when a relaunch would silently
    change the running eval protocol.

    **No override flag exists** (design constraint, mirroring
    ``core.run_identity.MaterialConfigDiffError``): a deliberate protocol
    change is a new eval namespace with recorded lineage, never mixed
    evidence under one store.

    Attributes:
        config_diff: Differing material :class:`EvalConfig` fields, name ->
            ``(stored, new)``.
        protocol_diff: Differing protocol-stamp fields, name ->
            ``(stored, current)``.
    """

    def __init__(
        self,
        config_diff: Mapping[str, tuple[Any, Any]],
        protocol_diff: Mapping[str, tuple[Any, Any]],
    ) -> None:
        self.config_diff = dict(config_diff)
        self.protocol_diff = dict(protocol_diff)
        fields = ", ".join(sorted({*self.config_diff, *self.protocol_diff}))
        super().__init__(f"eval relaunch refused: field(s) differ: {fields}")


def _diff_eval_configs(stored: EvalConfig, new: EvalConfig) -> dict[str, tuple[Any, Any]]:
    """Return every material :class:`EvalConfig` field on which ``stored``/``new`` differ.

    Args:
        stored: The previously recorded config.
        new: The config freshly passed on this invocation.

    Returns:
        ``{field_name: (stored_value, new_value)}`` over exactly
        :data:`_MATERIAL_FIELDS`.
    """
    diff: dict[str, tuple[Any, Any]] = {}
    for name in _MATERIAL_FIELDS:
        old_value = getattr(stored, name)
        new_value = getattr(new, name)
        if old_value != new_value:
            diff[name] = (old_value, new_value)
    return diff


def resolve_eval_launch(run_dir: Path | str, config: EvalConfig) -> EvalConfig:
    """Resolve one eval-harness launch against any already-recorded provenance.

    A brand-new eval namespace (no ``eval/config.json`` yet) simply records
    ``config`` (:func:`write_eval_provenance`) and returns it. An existing
    namespace instead compares every material :class:`EvalConfig` field
    against the stored one, and separately recomputes the current
    ``core.eval_protocol`` registry stamp and compares it against the one
    recorded at first launch -- refusing on *any* difference, of either
    kind, naming every offending field. **No override flag exists**: a
    deliberate protocol change is a new eval namespace with recorded
    lineage, never mixed evidence under one store.

    Args:
        run_dir: The watched run's root directory.
        config: The config freshly passed on this invocation.

    Returns:
        The config to actually run with -- ``config`` itself; on a
        successful relaunch this is, by construction, field-for-field equal
        to the stored one already (over :data:`_MATERIAL_FIELDS`).

    Raises:
        EvalRelaunchRefusedError: If any material :class:`EvalConfig` field
            or protocol stamp differs from what was already recorded.
    """
    path = eval_config_path(run_dir)
    if not path.exists():
        require_recorded_eval_config(run_dir)
        write_eval_provenance(run_dir, config)
        return config
    return validate_eval_provenance(run_dir, config)


def validate_eval_provenance(run_dir: Path | str, config: EvalConfig) -> EvalConfig:
    """Refuse material/protocol drift without creating or writing provenance."""
    if not eval_config_path(run_dir).exists():
        require_recorded_eval_config(run_dir)
        return config
    return _check_eval_provenance(read_eval_provenance(run_dir), config)


def _check_eval_provenance(stored: StoredEvalConfig, config: EvalConfig) -> EvalConfig:
    config_diff = _diff_eval_configs(stored.config, config)

    current_fingerprint = protocol_fingerprint()
    protocol_diff: dict[str, tuple[Any, Any]] = {}
    if stored.protocol_version != PROTOCOL_VERSION:
        protocol_diff["protocol_version"] = (stored.protocol_version, PROTOCOL_VERSION)
    if stored.protocol_fingerprint != current_fingerprint:
        protocol_diff["protocol_fingerprint"] = (stored.protocol_fingerprint, current_fingerprint)

    if config_diff or protocol_diff:
        raise EvalRelaunchRefusedError(config_diff, protocol_diff)
    return config


# --- membership arithmetic: exactly versions 1..K, on disk, right now ----------

#: The run's checkpoint directory, relative to its root -- mirrors the
#: literal ``scripts/run_selfplay.py`` launches the M3 learner against
#: (``ckpt_dir=root / "checkpoints"``) and ``core/acceptance.py`` reads back.
_CHECKPOINTS_DIRNAME = "checkpoints"


def checkpoint_dir(run_dir: Path | str) -> Path:
    """Return the watched run's checkpoint directory.

    Args:
        run_dir: The watched run's root directory.

    Returns:
        ``<run_dir>/checkpoints`` -- ``core.checkpoint``'s namespace.
    """
    return Path(run_dir) / _CHECKPOINTS_DIRNAME


def watched_k_total(run_dir: Path | str) -> int:
    """Return the watched run's fixed, total checkpoint count *K*.

    Args:
        run_dir: The watched run's root directory (must carry
            ``core.run_identity``'s recorded ``config.json``).

    Returns:
        ``core.run_identity.read_stored_config(run_dir).run.training.checkpoint_count``
        -- the same read ``core.eval_stats.build_verdict`` uses for
        ``k_target``.

    Raises:
        FileNotFoundError: If ``run_dir`` has no recorded ``config.json``.
    """
    return read_stored_config(run_dir).run.training.checkpoint_count


def schedulable_versions(run_dir: Path | str, k_total: int) -> tuple[int, ...]:
    """Return the member checkpoint versions currently eligible for scheduling.

    Exactly versions ``1..k_total`` whose immutable ``ckpt-<version>.pt``
    file is present on disk right now, ascending. Version ``0`` (the
    published, recorded seed init) is never a member and is excluded even if
    present; the rolling ``resume.pt`` snapshot and the ``latest`` pointer
    can never appear at all, structurally --
    :func:`core.checkpoint.list_published_versions` only ever matches
    ``ckpt-<digits>.pt`` filenames, so nothing else this directory might
    contain is ever consulted, let alone scheduled.

    Args:
        run_dir: The watched run's root directory.
        k_total: The run's fixed, total checkpoint count *K*
            (:func:`watched_k_total`).

    Returns:
        The schedulable versions, ascending.

    Raises:
        ValueError: If ``k_total < 1``.
    """
    if k_total < 1:
        raise ValueError(f"k_total must be >= 1, got {k_total}")
    published = list_published_versions(checkpoint_dir(run_dir))
    return tuple(v for v in published if 1 <= v <= k_total)


# --- cell-scheduling arithmetic: one member's full required cell-id set --------

#: Only form 7's candidate identity meets rung-8 historical opponents (design
#: doc §9's cell semantics: "form 7 additionally meets the rung-7 forms of
#: selected historical checkpoints... it is this form's rating that §1
#: reports"). Forms 5/6 never do, regardless of what a caller's ``forms``
#: sequence contains.
RUNG8_CANDIDATE_FORM = 7


def agent_identity(rung: int, version: int, *, eval_sims: int = EVAL_SIMS) -> str:
    """Return a form identity, including non-production search budgets.

    Mirrors ``core.eval_agents``' ``NetworkPolicyAgent``/``SearchAgent``
    naming and ``core.eval_store.CellId.candidate_identity`` exactly -- a
    read of that pinned convention, not a second, independent source of
    truth for it.

    Args:
        rung: The agent's form/rung number (5, 6, or 7 in v1).
        version: The checkpoint's model-version ordinal.
        eval_sims: Search budget for forms 6/7; only 512 uses bare v1 names.

    Returns:
        The identity string.
    """
    if rung in (6, 7):
        _validate_search_budget(eval_sims)
        return SearchForm.parse(rung).identity(version, eval_sims)
    return f"rung{rung}-v1-{version}"


def required_cell_ids(
    member_version: int,
    profile: EvalProfile,
    available_versions: Sequence[int],
    k_total: int,
    forms: Sequence[int],
    *,
    lag_divisor: int = RUNG8_LAG_DIVISOR,
    earliest: int = RUNG8_EARLIEST_VERSION,
    eval_sims: int = EVAL_SIMS,
) -> list[str]:
    """Return one member's full required cell-id set (design doc §9's cell semantics).

    Every configured form of ``member_version`` plays every network-free
    rung the game's :class:`~core.eval_profile.EvalProfile` declares (forms x
    rungs -- 3 x 4 = 12 cells at the production ladder), plus -- form 7 only
    (:data:`RUNG8_CANDIDATE_FORM`), and only if 7 is among ``forms`` -- the
    rung-8 historical opponents :func:`core.eval_agents.historical_opponents`
    selects.

    Args:
        member_version: The candidate checkpoint's version (>= 1).
        profile: The game's declared network-free ladder.
        available_versions: Every member version currently schedulable
            (:func:`schedulable_versions`) -- must include ``member_version``
            itself (``core.eval_agents.historical_opponents``' own domain
            check).
        k_total: The run's fixed, total checkpoint count *K*.
        eval_sims: Search budget stamped in both candidate and historical identities.
        lag_divisor: Historical lag divisor from the resolved config.
        earliest: Always-included historical member from the resolved config.
        forms: The checkpoint-parameterized agent forms to schedule (a
            non-empty subset of ``{5, 6, 7}`` in v1 -- typically
            ``EvalConfig.forms``).

    Returns:
        Every required cell id, deduplicated, in ascending (string) order.

    Raises:
        ValueError: If ``member_version < 1``, ``forms`` is empty, or
            propagated from :func:`core.eval_agents.historical_opponents`
            (e.g. ``member_version`` is not itself a member of
            ``available_versions``).
    """
    return _required_cells_for_opponents(
        member_version,
        tuple(profile.rung_identity(rung) for rung in profile.rungs()),
        available_versions,
        k_total,
        forms,
        lag_divisor=lag_divisor,
        earliest=earliest,
        eval_sims=eval_sims,
    )


def _required_cells_for_opponents(
    member_version: int,
    opponent_identities: Sequence[str],
    available_versions: Sequence[int],
    k_total: int,
    forms: Sequence[int],
    *,
    lag_divisor: int,
    earliest: int,
    eval_sims: int,
) -> list[str]:
    if member_version < 1:
        raise ValueError(f"member_version must be >= 1, got {member_version}")
    forms_sorted = sorted(set(forms))
    if not forms_sorted:
        raise ValueError("forms must be non-empty")

    cells = {
        build_cell_id(
            member_version,
            form,
            opponent,
            candidate_identity=agent_identity(form, member_version, eval_sims=eval_sims),
        )
        for form in forms_sorted
        for opponent in opponent_identities
    }
    if RUNG8_CANDIDATE_FORM in forms_sorted:
        for u in historical_opponents(
            available_versions,
            member_version,
            k_total=k_total,
            lag_divisor=lag_divisor,
            earliest=earliest,
        ):
            cells.add(
                build_cell_id(
                    member_version,
                    RUNG8_CANDIDATE_FORM,
                    agent_identity(RUNG8_CANDIDATE_FORM, u, eval_sims=eval_sims),
                    candidate_identity=agent_identity(
                        RUNG8_CANDIDATE_FORM, member_version, eval_sims=eval_sims
                    ),
                )
            )
    return sorted(cells)


def cell_seed(eval_seed: int, cell_id: str) -> int:
    """Return one cell's per-cell seed (design doc §9; tasks/m4/009).

    ``derive_seed(eval_seed, PURPOSE_EVAL, cell_id)`` -- a pure function of
    the harness's own root seed and the finished cell id string, so any cell
    is reproducible in isolation and a resumed cell reaches exactly the same
    seed an uninterrupted run would have used
    (``core.runner.play_pairs``'s own per-pair seeds derive from this in
    turn, keyed by pair index -- see that module's docstring).

    Args:
        eval_seed: The harness's own root seed (``EvalConfig.eval_seed``).
        cell_id: The finished cell id (:func:`core.eval_store.build_cell_id`).

    Returns:
        The cell's seed, in ``[0, 2**64)``.
    """
    return derive_seed(eval_seed, PURPOSE_EVAL, cell_id)


# --- watch/resume/catch-up loop (tasks/m4/009 subtask 9.2) ---------------------
#
# The long-lived process itself: poll the watched run for member checkpoints
# not yet complete in the task-5 manifest, play every missing cell through
# core.runner.play_pairs, and survive being killed and relaunched idempotently
# -- a resumed cell picks up at its next missing pair
# (core.eval_store.open_cell_for_write's own contract), and a checkpoint
# published while this process was down is simply on disk the next time
# schedulable_versions() looks. This process is the sole writer of run_dir's
# eval manifest for the duration of one run_watch_loop call -- the m3
# task-11 single-writer discipline, applied to the eval namespace.


def _network_agent_factory(
    evaluator: Evaluator, version: int, form: int, sims: int
) -> AgentFactory:
    """Give both local and remote evaluation the same agent construction."""
    if form == 5:
        return lambda seed: NetworkPolicyAgent(evaluator, version)
    if form not in (6, 7):
        raise ValueError(f"form must be 5, 6, or 7, got {form}")
    return lambda seed: SearchAgent(evaluator, version, form=form, sims=sims)


@dataclass
class _RemoteAgents:
    """Build agents whose fresh leaf evaluations run in the parent."""

    codec: LeafCodec
    exchange: Exchange
    eval_sims: int

    def candidate_factory(self, version: int, form: int) -> AgentFactory:
        score = GroupedEvaluator(self.codec, self.exchange, version)
        return _network_agent_factory(score, version, form, self.eval_sims)

    def historical_factory(self, version: int) -> AgentFactory:
        return self.candidate_factory(version, 7)


@dataclass
class _CandidateCache:
    """Keep the current candidate and its required opponents on the evaluation device.

    Both schedulers group work by member. Its forms 5, 6 and 7 share a
    single evaluator across cells and mirrored pairs. The historical role
    always goes through the separate fingerprint check in
    :func:`core.eval_agents.historical_opponent_factory`.

    Changing candidates releases the previous member's entries. Each
    process therefore retains at most one candidate and the three possible
    opponents from :func:`core.eval_agents.historical_opponents`. A later
    matchup can reload an immutable checkpoint and recheck its fingerprint.
    This matters on CUDA, where all workers share the training GPU.

    Attributes:
        ckpt_dir: The watched run's checkpoint directory.
        game: The live game/adapter every load is validated and evaluated
            against.
        device: Torch device for inference.
        eval_sims: The rung-6/7 (and rung-8) search-form simulation budget *S*.
    """

    ckpt_dir: Path
    game: Game
    device: str
    eval_sims: int
    _candidate: tuple[Evaluator, int] | None = field(default=None, init=False)
    _historical: dict[int, AgentFactory] = field(default_factory=dict, init=False)

    def candidate_factory(self, version: int, form: int) -> AgentFactory:
        """Return the ``AgentFactory`` for one candidate version's rung ``form``.

        Load once per active member and share the result across all forms.

        Args:
            version: The candidate checkpoint's version.
            form: ``5``, ``6``, or ``7``.

        Returns:
            A ``seed -> Agent`` factory matching ``core.runner.AgentFactory``.

        Raises:
            ValueError: If ``form`` is not ``5``, ``6``, or ``7``.
        """
        if form not in (5, 6, 7):
            raise ValueError(f"form must be 5, 6, or 7, got {form}")
        if self._candidate is None or self._candidate[1] != version:
            self._historical.clear()
            path = published_checkpoint_path(self.ckpt_dir, version)
            self._candidate = load_eval_network(path, self.game, self.device)
        return _network_agent_factory(*self._candidate, form, self.eval_sims)

    def historical_factory(self, version: int) -> AgentFactory:
        """Return the rung-8 ``AgentFactory`` for historical opponent ``version``.

        Check the historical fingerprint on first use for each candidate.
        Later pairs for that matchup reuse the validated factory.

        Args:
            version: The historical checkpoint's version.

        Returns:
            A ``seed -> SearchAgent`` factory (rung-7 form).

        Raises:
            core.checkpoint.FingerprintMismatchError: If the pre-load assert
                fails (first use only -- see
                :func:`core.eval_agents.assert_historical_checkpoint_matches_live_game`).
        """
        if version not in self._historical:
            self._historical[version] = historical_opponent_factory(
                self.ckpt_dir, self.game, version, device=self.device, sims=self.eval_sims
            )
        return self._historical[version]


_HISTORICAL_OPPONENT_PATTERN = re.compile(r"^rung7-v1-(?:s(\d+)-)?(\d+)$")


def _historical_opponent_version(opponent_id: str) -> int | None:
    """Invert :func:`agent_identity`'s rung-7 form for a historical opponent.

    Args:
        opponent_id: A cell's opponent identity string.

    Returns:
        The historical checkpoint version ``opponent_id`` names, or ``None``
        if it does not match the ``f"rung7-v1-{version}"`` pattern at all
        (i.e. it is one of the profile's own network-free rung identities,
        e.g. ``"random"``).
    """
    match = _HISTORICAL_OPPONENT_PATTERN.match(opponent_id)
    return int(match.group(2)) if match else None


def _schedule_record(
    run_id: str,
    k_total: int,
    config: EvalConfig,
    opponents: Sequence[str],
    encoding: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind a declared ladder to its inputs, excluding location and worker settings."""
    binding = {
        "run_id": run_id,
        "checkpoint_count": k_total,
        "material": {key: getattr(config, key) for key in _MATERIAL_FIELDS},
        "opponents": sorted(opponents),
        "candidate_fingerprint": dict(encoding),
    }
    digest = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    return {
        "schema_version": 1,
        "opponents": binding["opponents"],
        "candidate_fingerprint": binding["candidate_fingerprint"],
        "sha256": digest,
    }


def _read_schedule(
    path: Path, run_id: str, k_total: int, config: EvalConfig
) -> tuple[list[str], dict[str, Any]]:
    """Verify a watch's independent record of the ladder and encoding."""
    record = loads_unique(path.read_text(encoding="utf-8"))
    if (
        not isinstance(record, dict)
        or type(record.get("schema_version")) is not int
        or record["schema_version"] != 1
    ):
        raise ValueError("invalid eval/schedule.json")
    names = record.get("opponents")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name for name in names)
        or names != sorted(set(names))
    ):
        raise ValueError("invalid opponents in eval/schedule.json")
    encoding = record.get("candidate_fingerprint")
    if not isinstance(encoding, dict) or record != _schedule_record(
        run_id, k_total, config, names, encoding
    ):
        raise ValueError("eval/schedule.json disagrees with recorded inputs")
    return names, encoding


def _verify_published_cells(
    run_dir: Path,
    published: tuple[int, str],
    headers: Mapping[str, CellHeader],
    hashes: Mapping[str, str],
    *,
    recover: Callable[[int, Sequence[int]], list[str]] | None,
) -> list[str]:
    """Check the earlier prefix and return any unregistered cells the writer must verify."""
    count, expected = published
    recovered = []
    prefix = {
        cid: hashes[cid]
        for cid, header in headers.items()
        if header.cell_id.candidate_version <= count
    }
    if recover is not None:
        # Only the exclusive writer may reopen unregistered files. An intact
        # prefix can be registered again without replaying a single pair.
        versions = range(1, count + 1)
        for version in versions:
            for cid in recover(version, versions):
                if cid not in prefix:
                    try:
                        data = cell_path(run_dir, cid).read_bytes()
                    except FileNotFoundError as exc:
                        raise ValueError(f"missing previously published cell {cid}") from exc
                    prefix[cid] = hashlib.sha256(data).hexdigest()
                    recovered.append(cid)
    if evidence_fingerprint(count, prefix) != expected:
        raise ValueError(f"evaluation disagrees with the published prefix of {count} members")
    return recovered


def validate_recorded_evaluation(
    run_dir: Path,
    members: Mapping[str, Any],
    headers: Mapping[str, CellHeader],
    hashes: Mapping[str, str],
    *,
    published: tuple[int, str] | None,
    profile_opponents: Sequence[str] | None = None,
    encoding: Mapping[str, Any] | None = None,
) -> None:
    """Check the registered schedule and completed headers from one manifest read.

    A live watch supplies its own ladder and encoding, including on an old
    store's first restart. Offline readers of older executions can check
    consistency across forms and members but cannot infer an opponent erased
    everywhere. Never consult today's checkpoint files to reconstruct history.
    """
    recovering = profile_opponents is not None
    require_recorded_eval_config(run_dir)
    stored = read_eval_provenance(run_dir)
    config = stored.config
    _check_eval_provenance(stored, config)
    run_id = read_run_record(run_dir).run_id
    k_total = watched_k_total(run_dir)
    path = eval_schedule_path(run_dir)
    if path.exists():
        names, fingerprint = _read_schedule(path, run_id, k_total, config)
        if profile_opponents is not None and names != sorted(profile_opponents):
            raise ValueError("live opponents disagree with eval/schedule.json")
        if encoding is not None and encoding != fingerprint:
            raise ValueError("live candidate_fingerprint disagrees with eval/schedule.json")
        profile_opponents, encoding = names, fingerprint
    elif profile_opponents is None:
        opponents = {
            parse_cell_id(cid).opponent_id
            for member in members.values()
            for cid in member["required_cells"]
        }
        profile_opponents = sorted(o for o in opponents if _historical_opponent_version(o) is None)

    def required(version: int, versions: Sequence[int]) -> list[str]:
        return _required_cells_for_opponents(
            version,
            profile_opponents,
            versions,
            k_total,
            config.forms,
            lag_divisor=config.rung8_lag_divisor,
            earliest=config.rung8_earliest_version,
            eval_sims=config.eval_sims,
        )

    versions = sorted(int(key) for key in members)
    for version in versions:
        expected = required(version, versions)
        actual = members[str(version)]["required_cells"]
        if not profile_opponents or sorted(actual) != expected:
            changed = sorted(set(actual) ^ set(expected))
            raise ValueError(f"member {version}: inconsistent required cells {changed!r}")

    expected_config = config.as_eval_config_snapshot()
    if encoding is None and headers:
        encoding = next(iter(headers.values())).candidate_fingerprint

    def check_header(cid: str, header: CellHeader) -> None:
        if header.run_id != run_id:
            raise ValueError(f"{cid}: run_id disagrees with the watched run")
        if header.eval_config != expected_config:
            raise ValueError(f"{cid}: eval_config disagrees with eval/config.json")
        if header.cell_seed != cell_seed(config.eval_seed, cid):
            raise ValueError(f"{cid}: cell_seed disagrees with eval/config.json")
        if header.candidate_fingerprint != encoding:
            raise ValueError(f"{cid}: candidate_fingerprint disagrees with the run encoding")

    for cid, header in headers.items():
        check_header(cid, header)
    if published is not None:
        recovered = _verify_published_cells(
            run_dir, published, headers, hashes, recover=required if recovering else None
        )
        for cid in recovered:
            header, _ = read_cell(cell_path(run_dir, cid))
            check_header(cid, header)


def _resolve_opponent_factory(
    opponent_id: str,
    rung_identities: Mapping[str, AgentFactory],
    cache: _CandidateCache | _RemoteAgents,
) -> AgentFactory:
    """Resolve one cell's opponent identity string to the factory that builds it.

    Args:
        opponent_id: The cell's opponent identity (a frozen network-free
            rung's identity, or a rung-8 historical ``"rung7-v1-<u>"`` one).
        rung_identities: ``{profile.rung_identity(r): profile.network_free_rungs[r]
            for r in profile.rungs()}`` -- every frozen rung this game declares.
        cache: This loop's checkpoint-load cache (used for the historical case
            only).

    Returns:
        The opponent's ``AgentFactory``.

    Raises:
        ValueError: If ``opponent_id`` matches neither a declared network-free
            rung identity nor the rung-8 historical pattern -- an id this
            process's own scheduling arithmetic (:func:`required_cell_ids`)
            could never have produced, so this signals a store/profile
            mismatch rather than an expected runtime case.
    """
    if opponent_id in rung_identities:
        return rung_identities[opponent_id]
    historical_version = _historical_opponent_version(opponent_id)
    if historical_version is not None:
        factory = cache.historical_factory(historical_version)
        if factory(0).name != opponent_id:
            raise ValueError(
                f"historical opponent identity {opponent_id!r} disagrees with configured budget"
            )
        return factory
    raise ValueError(
        f"opponent id {opponent_id!r} is neither one of the profile's declared "
        f"network-free rung identities {sorted(rung_identities)} nor a rung-8 "
        "historical identity"
    )


def _check_cell_factories(
    parsed: CellId, candidate_factory: AgentFactory, opponent_factory: AgentFactory
) -> None:
    """Refuse to play a cell whose factories build agents under other identities.

    Args:
        parsed: The cell's parsed identity.
        candidate_factory: The candidate agent's factory.
        opponent_factory: The opponent agent's factory.

    Raises:
        ValueError: If either factory's agent name disagrees with the cell id.
    """
    if candidate_factory(0).name != parsed.candidate_identity:
        raise ValueError("candidate identity disagrees with configured factory")
    if opponent_factory(0).name != parsed.opponent_id:
        raise ValueError("opponent identity disagrees with configured factory")


def _open_pending_cell(
    run_dir: Path,
    run_id: str,
    config: EvalConfig,
    parsed: CellId,
    candidate_fingerprint: Mapping[str, Any],
) -> int:
    """Create (or reopen) one cell's file under its header; return its next pair index.

    Args:
        run_dir: The watched run's root directory.
        run_id: The watched run's identity.
        config: This launch's resolved :class:`EvalConfig`.
        parsed: The cell's parsed identity.
        candidate_fingerprint: The live game's artifact fingerprint.

    Returns:
        The index of the first pair not yet recorded in the cell file
        (:func:`core.eval_store.open_cell_for_write`'s own contract).
    """
    header = build_header(
        run_id=run_id,
        cell_id=parsed,
        candidate_identity=parsed.candidate_identity,
        opponent_identity=parsed.opponent_id,
        eval_config=config.as_eval_config_snapshot(),
        candidate_fingerprint=candidate_fingerprint,
        cell_seed=cell_seed(config.eval_seed, parsed.to_string()),
    )
    return open_cell_for_write(run_dir, header)


def _play_pending_cell(
    run_dir: Path,
    run_id: str,
    config: EvalConfig,
    game: Game,
    profile: EvalProfile,
    parsed: CellId,
    candidate_factory: AgentFactory,
    opponent_factory: AgentFactory,
    candidate_fingerprint: Mapping[str, Any],
) -> int:
    """Play one required cell to completion, resuming a partial one if needed.

    Args:
        run_dir: The watched run's root directory.
        run_id: The watched run's identity
            (``core.run_identity.read_run_record(run_dir).run_id``).
        config: This launch's resolved :class:`EvalConfig`.
        game: The live game/adapter to play on.
        profile: The game's declared eval profile (for its opening balancer).
        parsed: The cell's parsed identity (``candidate_version`` included).
        candidate_factory: The candidate agent's factory (mirrored-pair "A").
        opponent_factory: The opponent agent's factory (mirrored-pair "B").
        candidate_fingerprint: The live game's artifact fingerprint
            (``core.artifact_fingerprint.build_fingerprint(game)``).

    Returns:
        The number of pairs newly played and appended this call -- ``0`` for a
        cell whose file already had every pair recorded but was not yet marked
        complete in the manifest (e.g. a crash between the last append and
        :func:`core.eval_store.complete_cell` on a prior attempt).
    """
    cell_id = parsed.to_string()
    _check_cell_factories(parsed, candidate_factory, opponent_factory)
    start_index = _open_pending_cell(run_dir, run_id, config, parsed, candidate_fingerprint)
    remaining = config.pairs_per_cell - start_index
    played = 0
    if remaining > 0:
        file_path = cell_path(run_dir, cell_id)
        for pair_index in range(start_index, config.pairs_per_cell):
            results = play_pairs(
                game,
                candidate_factory,
                opponent_factory,
                n_pairs=1,
                seed=cell_seed(config.eval_seed, cell_id),
                opening_balancer=profile.opening_balancer,
                start_pair_index=pair_index,
            )
            append_pair_record(file_path, pair_result_to_record(results[0]))
            played += 1
    complete_cell(run_dir, cell_id)
    return played


# --- harness execution: parallel pair workers (design doc §9 "Harness execution") --
#
# How many mirrored pairs play at once, and with how many torch intra-op
# threads each, is an execution setting, never protocol: every pair's seeds
# are pure functions of (eval_seed, cell id, pair index), so a pair plays the
# same whichever process plays it. Workers only load checkpoints and play; the
# parent stays the eval namespace's sole writer and appends each cell's pairs
# strictly in ascending pair index, so a cell file is byte-identical to the
# serial loop's on a deterministic device.

_EXECUTION_FILENAME = "execution.json"

#: How long the parent waits on a worker message before re-checking that every
#: worker is still alive (a worker killed outright never reports an error).
_WORKER_POLL_SECONDS = 1.0


@dataclass(frozen=True)
class EvalExecution:
    """How one harness launch executes its games -- never what it plays (§9).

    None of the fields is material for the relaunch guard, fingerprinted, or
    stamped onto a cell header: they change no game. They are recorded on
    every ``--bench`` result, on the harness's per-launch execution record
    (:func:`read_eval_execution`), and on the pin-11 A/B's ON arm, which the
    launch execution must match.

    Attributes:
        workers: Worker processes playing pairs concurrently. The default
            single worker with one pair at a time uses the calling process.
        pairs_per_worker: Concurrent independent pairs per worker. Above
            one, the parent groups requests for the same frozen checkpoint.
        torch_threads: Torch intra-op threads per playing process, or ``None``
            to leave torch's own default in place.
    """

    workers: int = 1
    torch_threads: int | None = None
    pairs_per_worker: int = 1

    def __post_init__(self) -> None:
        """Validate execution settings.

        Raises:
            ValueError: If a count is not a positive integer. Only the
                thread count can be omitted. Booleans are rejected.
        """
        if isinstance(self.workers, bool) or not isinstance(self.workers, int):
            raise ValueError(f"workers must be a positive int, got {self.workers!r}")
        _positive(self.workers, "workers")
        if type(self.pairs_per_worker) is not int or self.pairs_per_worker < 1:
            raise ValueError("pairs_per_worker must be a positive int")
        if self.torch_threads is not None:
            if isinstance(self.torch_threads, bool) or not isinstance(self.torch_threads, int):
                raise ValueError(
                    f"torch_threads must be None or a positive int, got {self.torch_threads!r}"
                )
            _positive(self.torch_threads, "torch_threads")


#: A picklable, argument-free callable that rebuilds the watched game and its
#: eval profile inside a spawned worker (``games.registry.
#: build_eval_worker_setup`` at the script layer -- ``core/`` never imports
#: ``games.*``).
WorkerSetup = Callable[[], tuple[Game, EvalProfile]]


def _rung_identity_map(profile: EvalProfile) -> dict[str, AgentFactory]:
    """Map every declared network-free rung's identity to its factory."""
    return {
        profile.rung_identity(rung): profile.network_free_rungs[rung] for rung in profile.rungs()
    }


def eval_execution_path(run_dir: Path | str) -> Path:
    """Return ``<run_dir>/eval/execution.json``, the latest launch's execution record."""
    return eval_dir(run_dir) / _EXECUTION_FILENAME


def current_cpu_ids() -> list[int] | None:
    """Logical CPUs available to the caller and inherited by spawned workers."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    return sorted(os.sched_getaffinity(0))


def validate_cpu_ids(ids: Any) -> None:
    """Require canonical JSON arrays. Booleans and integral floats are not CPU IDs."""
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int or i < 0 for i in ids)
        or ids != sorted(set(ids))
    ):
        raise ValueError("cpu_ids must be a nonempty sorted list of distinct nonnegative integers")


def write_eval_execution(
    run_dir: Path | str, *, device: str, workers: int, torch_threads: int, pairs_per_worker: int = 1
) -> dict[str, Any]:
    """Record the execution the current launch actually plays under.

    Unlike the provenance file this is rewritten by every launch: execution is
    not material, so a relaunch may change it, and the pin-11 liveness report
    judges an A/B against whatever the harness last launched with.

    Args:
        run_dir: The watched run's root directory.
        device: The eval device (``EvalConfig.device``).
        workers: Worker processes playing pairs.
        pairs_per_worker: Active pairs per worker. Absent in legacy and ordinary records.
        torch_threads: Torch intra-op threads per playing process, as torch
            reported them inside that process.

    Returns:
        The record written.
    """
    record = {
        "device": device,
        "workers": workers,
        "torch_threads": torch_threads,
        "launched_at": time.time(),
    }
    if type(pairs_per_worker) is not int or pairs_per_worker < 1:
        raise ValueError("pairs_per_worker must be a positive int")
    if pairs_per_worker > 1:
        record["pairs_per_worker"] = pairs_per_worker
    cpu_ids = current_cpu_ids()
    if cpu_ids is not None:
        record["cpu_ids"] = cpu_ids
    _atomic_write_json(eval_execution_path(run_dir), record)
    return record


def read_liveness_evidence(path: Path | str, *, optional: bool = False) -> dict[str, Any] | None:
    """Read a saved launch or A/B object. Only an absent optional file means no evidence."""
    path = Path(path)
    try:
        raw = path.read_text()
    except OSError as exc:
        if optional and isinstance(exc, FileNotFoundError) and not path.is_symlink():
            return None
        raise ValueError(f"cannot read {path.name}: {exc}") from exc

    try:
        record = loads_unique(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"{path.name} requires a JSON object")
    return record


def read_eval_execution(run_dir: Path | str) -> dict[str, Any] | None:
    """Return the latest launch's execution record, or ``None`` before any launch."""
    record = read_liveness_evidence(eval_execution_path(run_dir), optional=True)
    # The watch loop writes the schedule before it starts playing. Once
    # that exists, an absent execution cannot mean a standalone preflight.
    if record is None and eval_schedule_path(run_dir).exists():
        raise ValueError("missing execution.json for the recorded evaluation schedule")
    return record


def _pair_player(
    game: Game, profile: EvalProfile, cache: _CandidateCache | _RemoteAgents, eval_seed: int
) -> Play:
    """One worker lane, sharing no mutable game or agent state with other lanes."""
    rung_identities = _rung_identity_map(profile)
    active_cell = candidate = opponent = None

    def play(cell_id: str, version: int, pair_index: int) -> PairRecord:
        nonlocal active_cell, candidate, opponent
        if cell_id != active_cell:
            parsed = parse_cell_id(cell_id)
            candidate = cache.candidate_factory(version, parsed.rung)
            opponent = _resolve_opponent_factory(parsed.opponent_id, rung_identities, cache)
            _check_cell_factories(parsed, candidate, opponent)
            active_cell = cell_id
        (result,) = play_pairs(
            game,
            candidate,
            opponent,
            n_pairs=1,
            seed=cell_seed(eval_seed, cell_id),
            opening_balancer=profile.opening_balancer,
            start_pair_index=pair_index,
        )
        return pair_result_to_record(result)

    return play


def _grouped_player(setup: WorkerSetup, eval_seed: int, eval_sims: int, exchange: Exchange) -> Play:
    game, profile = setup()
    play = _pair_player(
        game, profile, _RemoteAgents(LeafCodec(game), exchange, eval_sims), eval_seed
    )
    prepare = profile.prepare_grouped
    if prepare is None:
        return play

    def play_ready(cell: str, version: int, index: int) -> PairRecord:
        nonlocal prepare
        if prepare is not None:
            # Keep first-use work on the benchmark clock. Idle lanes need no tables.
            prepare(game)
            prepare = None
        return play(cell, version, index)

    return play_ready


def _pair_worker_main(
    setup: WorkerSetup,
    ckpt_dir: str,
    device: str,
    eval_sims: int,
    eval_seed: int,
    torch_threads: int | None,
    parent_pid: int,
    tasks: Any,
    results: Any,
) -> None:
    """One pair worker's process body -- a ``spawn``-context ``Process`` target.

    Rebuilds the game, profile, and its own checkpoint-load cache, reports
    ``("ready", torch_threads)``, then plays one mirrored pair per
    ``(cell_id, version, pair_index)`` task, sending ``("pair", cell_id,
    record)`` back. Any failure sends ``("error", cell_id, traceback)`` and
    exits; a ``None`` task, or the parent disappearing, exits quietly.

    Args:
        setup: Rebuilds ``(game, profile)`` in this process.
        ckpt_dir: The watched run's checkpoint directory.
        device: Torch device for inference.
        eval_sims: The rung-6/7 (and rung-8) search budget *S*.
        eval_seed: The harness's root seed (:func:`cell_seed`).
        torch_threads: Intra-op threads to set, or ``None`` for torch's default.
        parent_pid: The parent's pid; a reparented worker exits.
        tasks: The shared task queue.
        results: The shared result queue.
    """
    cell_id = None
    try:
        if torch_threads is not None:
            torch.set_num_threads(torch_threads)
        game, profile = setup()
        cache = _CandidateCache(
            ckpt_dir=Path(ckpt_dir), game=game, device=device, eval_sims=eval_sims
        )
        # A factory closes over its evaluator. Retaining every cell here
        # would keep every old model alive after the member cache advances.
        play = _pair_player(game, profile, cache, eval_seed)
        results.put(("ready", torch.get_num_threads()))
        while os.getppid() == parent_pid:
            try:
                task = tasks.get(timeout=_WORKER_POLL_SECONDS)
            except queue.Empty:
                continue
            if task is None:
                return
            cell_id, version, pair_index = task
            results.put(("pair", cell_id, play(cell_id, version, pair_index)))
    except BaseException:
        results.put(("error", cell_id, traceback.format_exc()))


class _PairWorkerPool:
    """``W`` spawned pair workers sharing one task queue and one result queue.

    Lives for one :func:`run_watch_loop` (or :func:`bench_candidate`) call, so
    each worker can reuse a member's checkpoints across pairs. Every message is
    read through :meth:`next_pair`, which raises :class:`EvalWorkerError` on a
    reported failure or on a worker that exited without one.

    A failure or interrupt while spawning or waiting for the workers closes
    the pool (terminating the workers already started) before it propagates.
    """

    def __init__(
        self,
        workers: int,
        setup: WorkerSetup,
        *,
        ckpt_dir: Path,
        device: str,
        eval_sims: int,
        eval_seed: int,
        torch_threads: int | None,
    ) -> None:
        """Spawn the workers and wait until each reports ready.

        Args:
            workers: Number of worker processes.
            setup: Rebuilds ``(game, profile)`` in each worker.
            ckpt_dir: The watched run's checkpoint directory.
            device: Torch device for inference.
            eval_sims: The rung-6/7 (and rung-8) search budget *S*.
            eval_seed: The harness's root seed (:func:`cell_seed`).
            torch_threads: Intra-op threads per worker, or ``None`` for torch's
                default.

        Raises:
            EvalWorkerError: If a worker fails during setup or the workers
                report different thread counts.
            OSError: If a worker process cannot be started (already-started
                workers are terminated first).
        """
        context = multiprocessing.get_context("spawn")
        self._tasks = context.Queue()
        self._results = context.Queue()
        unstarted = [
            context.Process(
                target=_pair_worker_main,
                args=(
                    setup,
                    str(ckpt_dir),
                    device,
                    eval_sims,
                    eval_seed,
                    torch_threads,
                    os.getpid(),
                    self._tasks,
                    self._results,
                ),
                name=f"eval-pair-worker-{index}",
                daemon=True,
            )
            for index in range(workers)
        ]
        #: Only processes whose ``start()`` returned; ``close`` joins just these.
        self._processes: list[Any] = []
        try:
            for process in unstarted:
                process.start()
                self._processes.append(process)
            reported = {self._next("ready")[1] for _ in self._processes}
            if len(reported) != 1:
                raise EvalWorkerError(
                    f"pair workers disagree on their torch intra-op threads: {sorted(reported)}"
                )
        except BaseException:
            self.close(abort=True)
            raise
        #: Torch intra-op threads, as every worker reported them after setup.
        self.torch_threads = reported.pop()

    def _next(self, expected: str) -> tuple:
        """Return the next worker message of kind ``expected``.

        Raises:
            EvalWorkerError: On an ``error`` message, a message of another
                kind, or a worker that has exited.
        """
        while True:
            try:
                message = self._results.get(timeout=_WORKER_POLL_SECONDS)
            except queue.Empty:
                dead = [p for p in self._processes if not p.is_alive()]
                if dead:
                    codes = ", ".join(f"{p.name}={p.exitcode}" for p in dead)
                    raise EvalWorkerError(f"pair worker(s) exited unexpectedly: {codes}") from None
                continue
            if message[0] == "error":
                raise EvalWorkerError(f"pair worker failed on cell {message[1]!r}:\n{message[2]}")
            if message[0] != expected:
                raise EvalWorkerError(f"expected a {expected!r} message, got {message[0]!r}")
            return message

    def submit(self, cell_id: str, version: int, pair_index: int) -> None:
        """Queue one pair for whichever worker is free first."""
        self._tasks.put((cell_id, version, pair_index))

    def next_pair(self) -> tuple[str, PairRecord]:
        """Block until some worker finishes a pair; return ``(cell_id, record)``."""
        _, cell_id, record = self._next("pair")
        return cell_id, record

    def close(self, *, abort: bool = False) -> None:
        """Stop every worker -- after its queued work (default) or at once.

        Args:
            abort: Terminate immediately (an error path, with tasks possibly
                still queued) instead of letting workers drain to their
                ``None`` sentinel.
        """
        if not abort:
            for _ in self._processes:
                self._tasks.put(None)
            for process in self._processes:
                process.join(timeout=10)
        for process in self._processes:
            if process.is_alive():
                process.terminate()
            process.join()
        self._tasks.cancel_join_thread()
        self._tasks.close()
        self._results.close()


class _CellAppender:
    """Append one cell's pairs strictly in ascending index as workers return them.

    A pair that finishes ahead of a predecessor is held until every earlier
    index has been appended, so the cell file never depends on finishing
    order. A kill loses only held pairs, which the next launch replays from
    the cell's first missing index.

    Attributes:
        cell_id: The cell's finished id string.
        next_index: The next pair index the cell file expects.
        stop: One past the last pair index this cell plays.
    """

    def __init__(self, run_dir: Path, cell_id: str, start: int, stop: int) -> None:
        """Bind the appender to one cell file.

        Args:
            run_dir: The watched run directory.
            cell_id: The cell's finished id string.
            start: The first pair index still missing from the cell file.
            stop: One past the last pair index to play.
        """
        self.cell_id = cell_id
        self.next_index = start
        self.stop = stop
        self._path = cell_path(run_dir, cell_id)
        self._held: dict[int, PairRecord] = {}

    @property
    def complete(self) -> bool:
        """Whether every pair up to ``stop`` has been appended."""
        return self.next_index >= self.stop

    def add(self, record: PairRecord) -> int:
        """Hold ``record``, append every now-contiguous pair, and return how many.

        Raises:
            ValueError: If ``record``'s index is outside this cell's pending
                range or was already received.
        """
        index = record.pair_index
        if not self.next_index <= index < self.stop or index in self._held:
            raise ValueError(
                f"cell {self.cell_id!r}: unexpected pair index {index} "
                f"(pending [{self.next_index}, {self.stop}))"
            )
        self._held[index] = record
        appended = 0
        while self.next_index in self._held:
            append_pair_record(self._path, self._held.pop(self.next_index))
            self.next_index += 1
            appended += 1
        return appended


def _play_pending_parallel(
    pool: _PairWorkerPool | GroupedPairPool,
    run_dir: Path,
    run_id: str,
    config: EvalConfig,
    pending: Sequence[tuple[int, CellId]],
    candidate_fingerprint: Mapping[str, Any],
    on_cell_complete: Callable[[str], None],
) -> int:
    """Play every pending cell's missing pairs across ``pool``; return pairs appended.

    The parent opens (or reopens) each cell under its header, queues one task
    per missing pair in member/cell/pair order, then appends results through a
    :class:`_CellAppender` per cell and completes each cell the moment its
    last pair lands.

    Args:
        pool: The running worker pool.
        run_dir: The watched run's root directory.
        run_id: The watched run's identity.
        config: This launch's resolved :class:`EvalConfig`.
        pending: ``(member_version, parsed_cell_id)`` for every cell not yet
            complete, in scheduling order.
        candidate_fingerprint: The live game's artifact fingerprint.
        on_cell_complete: Called with each cell id once it is complete.

    Returns:
        The number of pairs newly appended.

    Raises:
        EvalWorkerError: If a worker fails, dies, or returns a pair for a cell
            this call never queued.
    """
    appenders: dict[str, _CellAppender] = {}
    for version, parsed in pending:
        cell_id = parsed.to_string()
        start = _open_pending_cell(run_dir, run_id, config, parsed, candidate_fingerprint)
        if start >= config.pairs_per_cell:
            complete_cell(run_dir, cell_id)
            on_cell_complete(cell_id)
            continue
        appenders[cell_id] = _CellAppender(run_dir, cell_id, start, config.pairs_per_cell)
        for pair_index in range(start, config.pairs_per_cell):
            pool.submit(cell_id, version, pair_index)

    appended = 0
    open_cells = len(appenders)
    while open_cells:
        cell_id, record = pool.next_pair()
        appender = appenders.get(cell_id)
        if appender is None:
            raise EvalWorkerError(f"pair worker returned a pair for unqueued cell {cell_id!r}")
        appended += appender.add(record)
        if appender.complete:
            complete_cell(run_dir, cell_id)
            on_cell_complete(cell_id)
            open_cells -= 1
    return appended


@contextmanager
def _torch_threads(torch_threads: int | None):
    """Set this process's torch intra-op threads for the block, then restore them."""
    previous = torch.get_num_threads()
    if torch_threads is not None:
        torch.set_num_threads(torch_threads)
    try:
        yield torch.get_num_threads()
    finally:
        torch.set_num_threads(previous)


@contextmanager
def _execution_pool(
    execution: EvalExecution,
    worker_setup: WorkerSetup | None,
    *,
    ckpt_dir: Path,
    config: EvalConfig,
):
    """Yield ``(pool_or_None, effective_torch_threads)`` for one harness call.

    A single serial worker plays in the caller under the requested
    thread count. Concurrent pairs use the grouped pool, including
    with one worker. Ordinary parallel play uses the original pool.

    Args:
        execution: The worker and torch-thread settings for this call.
        worker_setup: Picklable rebuild of ``(game, profile)`` for workers;
            required when workers or pairs per worker exceed one.
        ckpt_dir: The watched run's checkpoint directory.
        config: The harness config (device, search budget, seed).

    Yields:
        ``(pool, torch_threads)``: the pool (``None`` when in-process) and the
        intra-op thread count in effect.

    Raises:
        ValueError: If parallel execution lacks a picklable ``worker_setup``.
    """
    if execution.pairs_per_worker > 1:
        if worker_setup is None:
            raise ValueError("pairs_per_worker > 1 needs a picklable worker_setup")
        game, _ = worker_setup()
        with _torch_threads(execution.torch_threads) as threads:
            pool = GroupedPairPool(
                execution.workers,
                execution.pairs_per_worker,
                threads,
                prepare=partial(_grouped_player, worker_setup, config.eval_seed, config.eval_sims),
                load=partial(load_frozen_batch, ckpt_dir=ckpt_dir, game=game, device=config.device),
                historical_version=_historical_opponent_version,
                group_cuda=config.device == "cuda",
                pair_seed=lambda cell, index: derive_seed(
                    cell_seed(config.eval_seed, cell), "pair", index
                ),
            )
            try:
                yield pool, threads
            except BaseException:
                pool.close(abort=True)
                raise
            else:
                pool.close()
        return
    if execution.workers == 1:
        with _torch_threads(execution.torch_threads) as threads:
            yield None, threads
        return
    if worker_setup is None:
        raise ValueError("workers > 1 needs a picklable worker_setup to rebuild the game")
    pool = _PairWorkerPool(
        execution.workers,
        worker_setup,
        ckpt_dir=ckpt_dir,
        device=config.device,
        eval_sims=config.eval_sims,
        eval_seed=config.eval_seed,
        torch_threads=execution.torch_threads,
    )
    try:
        yield pool, pool.torch_threads
    except BaseException:
        pool.close(abort=True)
        raise
    else:
        pool.close()


@dataclass(frozen=True)
class WatchLoopResult:
    """Summary of one :func:`run_watch_loop` call.

    Attributes:
        polls: Number of poll cycles this call executed (always >= 1).
        pairs_played: Total mirrored pairs actually played and appended during
            this call (``0`` for a poll that found only already-complete work
            or nothing schedulable at all).
        completed_members: Every member version whose full required cell set
            was complete as of the last poll cycle, ascending -- includes a
            member that was already complete before this call started, not
            only ones finished during it.
        stopped_reason: Why the loop returned: ``"single_pass"`` (exactly one
            poll, regardless of completeness), ``"k_complete"`` (every member
            ``1..K`` is complete), or ``"idle"`` (``max_idle_polls``
            consecutive polls in a row played no new pairs).
    """

    polls: int
    pairs_played: int
    completed_members: tuple[int, ...]
    stopped_reason: str


class EvalWriterBusyError(ValueError):
    """Raised when another live process already holds the eval namespace's writer lock."""


@contextmanager
def _writer_lock(run_dir):
    """Hold the eval namespace's process-scoped, non-blocking writer lock.

    Raises:
        EvalWriterBusyError: If another process already holds it.
    """
    # Reject family roots before creating any eval artifacts.
    read_run_record(run_dir)
    read_stored_config(run_dir)
    directory = eval_dir(run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise EvalWriterBusyError(f"eval writer already running for {run_dir}") from None
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()))
        lock.flush()
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


@contextmanager
def report_lock(run_dir):
    """Serialize one snapshot-to-publish report transaction across processes.

    ``elo_curve.json``/``verdict.json`` are regenerated by both the live
    watch loop's report hook and a manual ``--report``, which never holds the
    writer lock. Each regeneration loads a snapshot, writes the curve, hashes
    it, then writes the verdict; two interleaved regenerations could pair one
    snapshot's statistics with another's curve fingerprint, or let an older
    snapshot's report replace a newer one. Holding this blocking, exclusive
    ``flock`` from snapshot load through the final write makes every
    regeneration atomic with respect to every other one, and -- because the
    cell store only ever grows -- a regeneration that waits always loads a
    snapshot at least as new as the one just published.

    Args:
        run_dir: The watched run's root directory.
    """
    directory = eval_dir(run_dir)
    # Never conjure a run root: a mistyped run_dir fails here, not silently.
    directory.mkdir(exist_ok=True)
    with (directory / ".report.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _exclusive_writer(function):
    """Hold a process-scoped, non-blocking lock through provenance and all writes."""

    @wraps(function)
    def locked(run_dir, *args, **kwargs):
        with _writer_lock(run_dir):
            return function(run_dir, *args, **kwargs)

    return locked


class _ReportCoalescer:
    """Call the report hook at most once per run of already-complete members.

    A member that becomes (or already is) complete only *marks* the report
    pending; the hook fires when play is about to start on a later member or
    at the end of a poll, for the newest pending member only. A relaunch over
    ``N`` already-complete members, or ``N`` members completed during one
    downtime, therefore costs one report regeneration rather than ``N``.
    A failed hook is logged and retried at the next flush.
    """

    def __init__(self, callback):
        self.callback = callback
        self.pending = None
        self.reported_through = 0

    def mark(self, version):
        if self.callback is not None and version > self.reported_through:
            self.pending = version if self.pending is None else max(self.pending, version)

    def flush(self):
        version, self.pending = self.pending, None
        if version is None or version <= self.reported_through:
            return
        try:
            self.callback(version)
        except Exception:
            logging.getLogger(__name__).exception(
                "eval report failed for member %s; retrying on next poll/relaunch", version
            )
        else:
            self.reported_through = version


def _check_observer_marks(off: Mapping, on: Mapping) -> None:
    """Keep optional actor observations consistent with the preflight observer."""
    keys = (
        "start_actor_timestamp",
        "end_actor_timestamp",
        "start_detection_seconds",
        "end_detection_seconds",
    )
    if not any(key in off or key in on for key in keys):
        return
    for arm in (off, on):
        values = [arm[key] for key in keys]
        if any(type(v) not in (float, int) or not math.isfinite(v) for v in values):
            raise ValueError("actor timestamps and detection delays must be finite numbers")
        start, end, first_delay, last_delay = values
        if end < start:
            raise ValueError("actor completion timestamps are out of order")
        if not (0 <= first_delay < 0.1 and 0 <= last_delay < 0.1):
            raise ValueError("detection delays must be non-negative and below 100 ms")


def _check_eval_reference(reference) -> None:
    """A recorded member and the reference's hash table must identify the same weights."""
    if isinstance(reference, str) and reference:
        return  # Earlier callers used an opaque identity.
    if not isinstance(reference, Mapping) or not reference:
        raise ValueError("ON window must identify its fixed eval_checkpoint")
    if "member" in reference or "members" in reference:
        member = reference.get("member")
        if type(member) is not int or member < 1:
            raise ValueError("eval_checkpoint must identify a published member")
        if "members" in reference:
            hashes, digest = reference["members"], reference.get("sha256")
            if (
                not isinstance(hashes, Mapping)
                or not isinstance(digest, str)
                or not digest
                or hashes.get(str(member)) != digest
            ):
                raise ValueError("eval_checkpoint hash does not match the selected member")


def _check_arm_identity(arm: Mapping, warmup: int) -> None:
    """Check each arm independently. Equal mappings can conflate 1, 1.0 and True."""
    for key in ("restored_checkpoint", "hardware_identity", "config_identity"):
        if not isinstance(arm[key], (str, Mapping)):
            raise ValueError(f"{key} must be an identifier or a structured record")

    restore = arm["restored_checkpoint"]
    if isinstance(restore, Mapping):
        for key in ("restored_games", "restored_steps"):
            if key in restore and (type(restore[key]) is not int or restore[key] < 0):
                raise ValueError(f"{key} must be a non-negative integer")
        if "restored_games" in restore:
            if arm["start_completed_games"] != restore["restored_games"] + warmup:
                raise ValueError("the warmup must begin at restored_games")
        if "restored_steps" in restore and arm["start_learner_steps"] < restore["restored_steps"]:
            raise ValueError("a learner counter precedes restored_steps")

    hardware = arm["hardware_identity"]
    if isinstance(hardware, Mapping):
        if "is_cuda" in hardware and type(hardware["is_cuda"]) is not bool:
            raise ValueError("hardware_identity.is_cuda must be a boolean")
        if "gpu_memory_bytes" in hardware:
            memory = hardware["gpu_memory_bytes"]
            if type(memory) is not int or memory <= 0:
                raise ValueError("hardware_identity.gpu_memory_bytes must be a positive integer")


def _check_trial_boundaries(off: Mapping, on: Mapping, warmup: int) -> None:
    """Check the common restore, OFF then ON ordering and any recorded play interval."""
    if off["end_monotonic"] > on["start_monotonic"]:
        raise ValueError("OFF must finish before ON starts on the same monotonic clock")
    if off["start_completed_games"] != on["start_completed_games"]:
        raise ValueError("both windows must begin at the same completed-game count")

    for arm in (off, on):
        _check_arm_identity(arm, warmup)

    _check_observer_marks(off, on)
    if "eval_games" in on:
        games = on["eval_games"]
        if type(games) is not int or games < 2 or games % 2:
            raise ValueError("eval_games must count one or more complete mirrored pairs")
    timing = ("eval_call_start", "eval_call_end", "eval_elapsed")
    if any(key in on for key in timing):
        start, end, elapsed = (on[key] for key in timing)
        if any(type(t) not in (int, float) or not math.isfinite(t) for t in (start, end, elapsed)):
            raise ValueError("ON evaluation timing must be finite")
        # The play timer excludes call overhead. Allow all overhead on either side.
        if (
            start < off["end_monotonic"]
            or not 0 < elapsed <= end - start
            or end - elapsed > on["start_monotonic"]
            or start + elapsed < on["end_monotonic"]
        ):
            raise ValueError("recorded evaluation must cover the entire ON window")


def compare_liveness_throughput(
    windows: Mapping[str, Any] | None,
    *,
    eval_device: str | None = None,
    throughput_counts: Mapping[str, int] | None = None,
    training_config_hash: str | None = None,
    eval_execution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare matched single-GPU off/on windows after a fixed game warmup.

    Both trials restore the same immutable checkpoint/optimizer/replay state,
    hardware, config and seeds. Boundaries are monotonic seconds with completed
    games and learner-step counters after warmup and after measure_games games.
    This function validates recorded evidence; it does not run the A/B trial.

    Args:
        windows: The recorded harness_off/harness_on evidence, or ``None``.
        eval_device: The harness's configured eval device the ON arm must use.
        throughput_counts: The watched run's configured
            ``{"warmup_games", "measure_games"}`` (design doc section 9 pin 11:
            each arm discards ``throughput.warmup_games`` completions and times
            the next ``throughput.measure_games``); the evidence's counts must
            equal them exactly, so a shorter, transient window cannot pass.
        training_config_hash: The watched run's original config digest, when
            validating evidence for a specific run.
        eval_execution: The harness's latest launch execution record
            (:func:`read_eval_execution`), or ``None`` before any launch. The
            ON records workers, threads and pairs per worker (default one).
            When they differ from this record the result is insufficient data
            (design doc §9 "Harness execution": an A/B holds only for the
            execution it was measured under), never a pass or a breach.

    Returns:
        The throughput half of the liveness report.

    Raises:
        ValueError: If the evidence is unmatched, invalid, or measured with
            counts other than the watched run's configured ones.
    """
    if windows is None:
        return {
            "throughput_degradation": None,
            "throughput_breached": None,
            "throughput_reason": "insufficient_data: supply matched harness_off/harness_on windows",
            "throughput_windows": None,
        }
    try:
        warmup = windows["warmup_games"]
        measure = windows["measure_games"]
        if any(
            isinstance(value, bool) or not isinstance(value, int) for value in (warmup, measure)
        ) or (warmup < 0 or measure < 1):
            raise ValueError(
                "warmup_games must be a non-negative and measure_games a positive integer"
            )
        if throughput_counts is None:
            raise ValueError(
                "the watched run's configured throughput counts are required to judge the A/B"
            )
        expected = (throughput_counts["warmup_games"], throughput_counts["measure_games"])
        if (warmup, measure) != expected:
            raise ValueError(
                f"A/B counts warmup_games={warmup}, measure_games={measure} do not match the "
                f"watched run's throughput.warmup_games={expected[0]}, "
                f"throughput.measure_games={expected[1]}"
            )
        off, on = windows["harness_off"], windows["harness_on"]
        for key in ("restored_checkpoint", "config_identity", "hardware_identity", "seeds"):
            if not off[key] or off[key] != on[key]:
                raise ValueError(f"off/on {key} must identify the same restored trial conditions")
        # Python considers 0 == False and 1 == 1.0, even inside equal mappings.
        for arm in (off, on):
            seeds = arm["seeds"]
            if not isinstance(seeds, Mapping) or any(type(v) is not int for v in seeds.values()):
                raise ValueError("seeds must be a mapping of integer values")
        if training_config_hash is not None and off["config_identity"] not in (
            training_config_hash,
            f"sha256:{training_config_hash}",
        ):
            raise ValueError("config_identity differs from the watched training config")
        if off["eval_active"] is not False or on["eval_active"] is not True:
            raise ValueError("eval must be idle OFF and active throughout ON")
        if eval_device is None:
            raise ValueError("the harness's configured eval device is required to judge the ON arm")
        if (
            type(on["eval_sims"]) is not int
            or on["eval_sims"] != EVAL_SIMS
            or on["eval_device"] != eval_device
        ):
            raise ValueError(
                f"ON window must use production eval_sims={EVAL_SIMS} and the configured "
                f"eval device {eval_device!r}"
            )
        _check_eval_reference(on["eval_checkpoint"])
        on_execution = {"workers": on["eval_workers"], "torch_threads": on["eval_torch_threads"]}
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in on_execution.values()
        ):
            raise ValueError("ON window must record positive eval_workers and eval_torch_threads")
        concurrency = on.get("eval_pairs_per_worker", 1)
        if type(concurrency) is not int or concurrency < 1:
            raise ValueError("ON window must record a positive integer eval_pairs_per_worker")
        on_execution["pairs_per_worker"] = concurrency
        if "eval_cpu_ids" in on or "training_cpu_ids" in on or "training_cpu_ids" in off:
            validate_cpu_ids(off.get("training_cpu_ids"))
            validate_cpu_ids(on.get("training_cpu_ids"))
            validate_cpu_ids(on.get("eval_cpu_ids"))
            if off["training_cpu_ids"] != on["training_cpu_ids"]:
                raise ValueError("off/on training_cpu_ids must match")
            on_execution["cpu_ids"] = on["eval_cpu_ids"]
        rates = {}
        steps_per_second = {}
        for name, window in (("harness_off", off), ("harness_on", on)):
            values = [
                window[key]
                for key in (
                    "start_monotonic",
                    "end_monotonic",
                    "start_completed_games",
                    "end_completed_games",
                    "start_learner_steps",
                    "end_learner_steps",
                )
            ]
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in values
            ):
                raise ValueError(f"{name}: throughput boundaries must be finite numbers")
            start, end, games_start, games_end, steps_start, steps_end = values
            if (
                end <= start
                or games_start < warmup
                or games_end - games_start != measure
                or steps_start < 0
                or steps_end <= steps_start
            ):
                raise ValueError(
                    f"{name}: positive duration/learner-step delta and "
                    "exactly measure_games completions required"
                )
            if any(not isinstance(value, int) for value in values[2:]):
                raise ValueError(f"{name}: counters must be integers")
            rates[name] = 3600 * measure / (end - start)
            steps_per_second[name] = (steps_end - steps_start) / (end - start)
            if not all(0 < r < math.inf for r in (rates[name], steps_per_second[name])):
                raise ValueError(f"{name}: throughput rates must be positive and finite")
        _check_trial_boundaries(off, on, warmup)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid throughput window evidence: {exc}") from exc
    if eval_execution is not None:
        if not isinstance(eval_execution, Mapping):
            raise ValueError("invalid eval launch record")
        on_execution["device"] = on["eval_device"]
        launched = {key: eval_execution.get(key) for key in on_execution}
        launched["pairs_per_worker"] = eval_execution.get("pairs_per_worker", 1)
        if "cpu_ids" in eval_execution:
            validate_cpu_ids(eval_execution["cpu_ids"])
            launched["cpu_ids"] = eval_execution["cpu_ids"]
        if launched != on_execution or any(
            type(launched[key]) is not int
            for key in ("workers", "torch_threads", "pairs_per_worker")
        ):
            return {
                "throughput_degradation": None,
                "throughput_breached": None,
                "throughput_reason": (
                    f"insufficient_data: the A/B ON arm ran {on_execution} but the harness "
                    f"launched with {launched}; record an A/B under the launch execution"
                ),
                "throughput_windows": windows,
            }
    degradation = 1 - rates["harness_on"] / rates["harness_off"]
    if not math.isfinite(degradation):
        raise ValueError("throughput degradation must be finite")
    return {
        "throughput_degradation": degradation,
        "throughput_breached": degradation > LIVENESS_MAX_THROUGHPUT_DEGRADATION + 1e-12,
        "throughput_reason": None,
        "throughput_windows": windows,
        "games_per_gpu_hour": rates,
        "learner_steps_per_second": steps_per_second,
    }


#: The versioned observation rules stamped onto every liveness report (pin 10's
#: stated exception; pin 11's sampling and window rules, in words).
LIVENESS_OBSERVATION_RULE = {
    "version": LIVENESS_OBSERVATION_RULE_VERSION,
    "lag": (
        "newest published member minus the snapshot's complete-member prefix as of "
        "each learner checkpoint_published marker, one sample per member publish; breach = "
        "lag > max_lag at breach_consecutive consecutive member versions; "
        "a complete series requires unique fields in the manifest, metrics and samples, "
        "no unreadable samples and one "
        "matching marker per member; lag must reach 0 "
        "after training ends"
    ),
    "throughput": (
        "paired A/B from one restored learner checkpoint and the watched config digest, "
        "matching game counters on a common monotonic clock: OFF (harness idle) then ON "
        "(harness playing at production S on its configured device, recording its "
        "worker count, intra-op threads and pairs per worker (default one)); "
        "where available, training CPU IDs must match across arms and evaluation CPU IDs "
        "must match the latest launch; "
        "each arm discards warmup_games "
        "completed games, then times exactly measure_games; recorded actor marks require "
        "ordered timestamps and detection delays below 100 ms on both arms; recorded "
        "evaluation game counts must cover whole mirrored pairs; degradation = 1 - "
        "ON_rate/OFF_rate, breach strictly above max_throughput_degradation; an ON "
        "arm whose device, workers, threads or pairs per worker differ from the latest launch "
        "execution is insufficient data. A recorded schedule requires execution.json. "
        "Require unique JSON fields and check identities and restore counters in both arms."
    ),
    "in_run_series": (
        "games_per_hour and learner_steps_per_sec between adjacent members, for "
        "monitoring only. Report unavailable rates as null. Missing game times affect "
        "all intervals. The throughput bound is judged on the A/B alone."
    ),
}


def _finite_metric(value: Any) -> bool:
    """A real JSON number within the range used for interval calculations."""
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False  # A JSON integer can exceed the floating-point range.


def _interval_rate(count: int | None, seconds: float | None, unit: int = 1) -> float | None:
    """Keep an unusable diagnostic independent of the other live observations."""
    if count is None or count < 0 or seconds is None or seconds <= 0:
        return None
    try:
        rate = unit * count / seconds
    except OverflowError:
        return None
    return rate if math.isfinite(rate) else None


class _MetricsTail:
    """Incrementally read the watched run's metrics files, one complete line at a time.

    Each epoch file is read from a remembered byte offset, so a tick parses only
    newly appended bytes. A trailing line without its newline (a live writer's
    append in flight) is left for the next read rather than parsed torn.
    """

    def __init__(self, run_dir, k_total):
        self.run_dir = Path(run_dir)
        self.k_total = k_total
        self.offsets: dict[Path, int] = {}
        self.markers: dict[int, dict[str, Any]] = {}
        self.game_deltas: list[tuple[float, int | None]] = []
        self.unplaced_games = False

    def poll(self) -> _MetricsTail:
        directory = metrics_dir(self.run_dir)
        if not directory.exists():
            return self
        for path in sorted(directory.iterdir()):
            match = _EPOCH_PATTERN.fullmatch(path.name)
            if not path.is_file() or match is None:
                continue
            proc = match.group("proc")
            offset = self.offsets.get(path, 0)
            with path.open("rb") as stream:
                stream.seek(offset)
                chunk = stream.read()
            end = chunk.rfind(b"\n") + 1
            if end == 0:
                continue
            self.offsets[path] = offset + end
            for line in chunk[:end].splitlines():
                if line.strip():
                    try:
                        for record in parse_metrics_line(line):
                            self._ingest(proc, record)
                    except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
                        # A lost actor flush can hide a completion at any time.
                        if proc.startswith("actor"):
                            self.unplaced_games = True
                        logging.getLogger(__name__).warning(
                            "skipping malformed metrics line in %s", path
                        )
        return self

    def _ingest(self, proc, record):
        if not isinstance(record, dict):
            raise ValueError("metrics record must be a JSON object")
        kind = record.get("kind")
        if kind == CHECKPOINT_PUBLISHED_KIND:
            version, timestamp = publication_identity(proc, record)
            if 1 <= version <= self.k_total:
                known = self.markers.get(version)
                if known is None or timestamp < known["timestamp"]:
                    self.markers[version] = {
                        "timestamp": timestamp,
                        "learner_step": record.get("learner_step"),
                    }
        elif kind == KIND_DELTA and record.get("series") == SERIES_GAMES_COMPLETED:
            timestamp, count = record.get("timestamp"), record.get("value")
            if not _finite_metric(timestamp):
                self.unplaced_games = True
                return
            # Actors serialize counts as floats. Never truncate fractional counts.
            valid = _finite_metric(count) and count >= 0 and count == int(count)
            self.game_deltas.append((timestamp, int(count) if valid else None))

    def _interval_games(self, start: float, end: float) -> int | None:
        if self.unplaced_games:
            return None
        games = 0
        for timestamp, count in self.game_deltas:
            if start < timestamp <= end:
                if count is None:
                    return None
                games += count
        return games

    def publish_timestamps(self) -> dict[int, float]:
        return {version: marker["timestamp"] for version, marker in self.markers.items()}

    def interval_series(self) -> list[dict[str, Any]]:
        """Per-publish-interval throughput between consecutive published members."""
        rows = []
        versions = sorted(self.markers)
        for previous, current in zip(versions, versions[1:], strict=False):
            if current != previous + 1:
                continue
            start, end = self.markers[previous], self.markers[current]
            seconds = end["timestamp"] - start["timestamp"]
            if not _finite_metric(seconds):
                seconds = None
            games = self._interval_games(start["timestamp"], end["timestamp"])
            left, right = start["learner_step"], end["learner_step"]
            steps = right - left if type(left) is type(right) is int and left >= 0 else None
            rows.append(
                {
                    "from_version": previous,
                    "to_version": current,
                    "interval_seconds": seconds,
                    "games_per_hour": _interval_rate(games, seconds, 3600),
                    "learner_steps_per_sec": _interval_rate(steps, seconds),
                }
            )
        return rows


def _stored_throughput_profile(run_dir) -> tuple[dict[str, int] | None, str | None]:
    """Return the configured counts and the digest before in-memory schema migration."""
    try:
        raw, launch = read_stored_config_document(run_dir)
    except FileNotFoundError:
        return None, None
    throughput = launch.run.throughput
    counts = {"warmup_games": throughput.warmup_games, "measure_games": throughput.measure_games}
    return counts, compute_document_hash(raw)


def _stored_eval_device(run_dir) -> str | None:
    try:
        return read_eval_provenance(run_dir).config.device
    except FileNotFoundError:
        return None


def build_liveness_report(
    run_dir: Path | str,
    *,
    throughput_windows: Mapping[str, Any] | None = None,
    eval_device: str | None = None,
) -> dict[str, Any]:
    """Return the liveness report, refreshing ``liveness.json`` when no harness is live.

    While a harness holds the writer lock, readers compute the report from its
    durable ``liveness.jsonl`` samples without writing. The live harness updates
    ``liveness.json`` on each publish and as the complete prefix advances.
    Recording matched off/on evidence is a write and takes the lock.

    Args:
        run_dir: The watched run's root directory.
        throughput_windows: Optional matched harness_off/harness_on evidence to
            validate and record (requires that no harness is live).
        eval_device: The harness's configured device, which the ON arm must
            match; defaults to the stored eval provenance's device.

    Returns:
        The liveness payload.

    Raises:
        EvalWriterBusyError: If ``throughput_windows`` is given while a harness
            holds the writer lock.
        ValueError: If new evidence is invalid or mismatches the current launch.
            Previously stored evidence is left intact.
    """
    run_dir = Path(run_dir)
    k_total = watched_k_total(run_dir)
    eval_device = eval_device or _stored_eval_device(run_dir)
    if throughput_windows is not None:
        with _writer_lock(run_dir):
            counts, digest = _stored_throughput_profile(run_dir)
            verdict = compare_liveness_throughput(
                throughput_windows,
                eval_device=eval_device,
                throughput_counts=counts,
                training_config_hash=digest,
                eval_execution=read_eval_execution(run_dir),
            )
            if verdict["throughput_reason"] is not None:
                raise ValueError(verdict["throughput_reason"])
            _atomic_write_json(
                eval_dir(run_dir) / "liveness-throughput.json", dict(throughput_windows)
            )
            monitor = _LivenessMonitor(run_dir, k_total, eval_device=eval_device)
            monitor.sample()
            return monitor.report()
    try:
        with _writer_lock(run_dir):
            monitor = _LivenessMonitor(run_dir, k_total, eval_device=eval_device)
            monitor.sample()
            return monitor.report()
    except EvalWriterBusyError:
        return _LivenessMonitor(run_dir, k_total, eval_device=eval_device, read_only=True).report(
            write=False
        )


def _lag_at(manifest, version, timestamp):
    """Reconstruct the complete prefix at one publish event, including after a crash."""
    for member in range(1, version + 1):
        required = manifest["members"].get(str(member), {}).get("required_cells", [])
        if not required or any(
            manifest["cells"][cid]["completed_at"] is None
            or manifest["cells"][cid]["completed_at"] > timestamp
            for cid in required
        ):
            return version - (member - 1)
    return 0


def _lag_status(samples, published, markers, manifest, k_total):
    """Only adjacent members can breach. A pass needs the full marker history."""
    by_version = {}
    for sample in samples:
        version = sample["published_version"]
        if type(version) is int:
            by_version.setdefault(version, []).append(sample)

    complete = len(samples) == k_total
    streak = 0
    breached = False
    for version in range(1, k_total + 1):
        rows = by_version.get(version, ())
        if len(rows) != 1 or version not in published:
            complete = False
            streak = 0
            continue
        sample = rows[0]
        lag = sample.get("lag")
        stamp = sample.get("timestamp")
        marker = (
            sample.get("source") == "publish_marker"
            and type(stamp) in (float, int)
            and markers.get(version) == stamp
        )
        # A later checkpoint observation can establish a lower bound on lag,
        # but only the publish marker can certify the full series.
        valid = (
            type(lag) is int
            and type(stamp) in (float, int)
            and math.isfinite(stamp)
            and (marker or sample.get("source") == "checkpoint_observation")
            and lag == _lag_at(manifest, version, stamp)
        )
        complete &= valid and marker
        streak = streak + 1 if valid and lag > LIVENESS_MAX_LAG else 0
        breached |= streak >= LIVENESS_BREACH_CONSECUTIVE
    return breached, complete


def _read_lag_sample(line: bytes, k_total: int) -> dict[str, Any]:
    """Decode one complete line before sorting it or trusting its member number."""
    row = loads_unique(line)
    if not isinstance(row, dict):
        raise ValueError("expected a lag sample")
    version, timestamp = row.get("published_version"), row.get("timestamp")
    if type(version) is not int or not 1 <= version <= k_total:
        raise ValueError("invalid lag sample member")
    if type(row.get("lag")) is not int or type(timestamp) not in (int, float):
        raise ValueError("invalid lag sample counters")
    if not math.isfinite(timestamp):
        raise ValueError("nonfinite lag sample time")
    # Never copy invalid numbers from optional fields into the public report.
    json.dumps(row, allow_nan=False)
    return row


class _LivenessMonitor:
    """Observe every newly published member while game play blocks the writer."""

    def __init__(self, run_dir, k_total, *, eval_device=None, read_only=False):
        self.run_dir = Path(run_dir)
        self.k_total = k_total
        self.eval_device = eval_device
        self.throughput_counts, self.config_hash = _stored_throughput_profile(run_dir)
        self.refresh_requested = threading.Event()
        self.path = eval_dir(run_dir) / "liveness.jsonl"
        self.tail = _MetricsTail(run_dir, k_total)
        self.samples = []
        self.invalid_samples = 0
        if self.path.exists():
            raw = self.path.read_bytes()
            complete = raw[: raw.rfind(b"\n") + 1]
            if not read_only and len(complete) != len(raw):
                # A crash mid-append left a torn final sample: drop it so the
                # next append starts on a fresh line; it is re-sampled below.
                with self.path.open("r+b") as stream:
                    stream.truncate(len(complete))
            for line in complete.split(b"\n"):
                if not line.strip():
                    continue
                try:
                    self.samples.append(_read_lag_sample(line, self.k_total))
                except (ValueError, OverflowError, RecursionError):
                    # Retain the original bytes. A bad line cannot prevent
                    # later publish events from being observed.
                    self.invalid_samples += 1
        self.seen = {sample["published_version"] for sample in self.samples}

    def sample(self) -> int:
        """Record a sample for each newly published member; return how many."""
        if len(self.seen) >= self.k_total:
            return 0
        unseen = [v for v in schedulable_versions(self.run_dir, self.k_total) if v not in self.seen]
        if not unseen:
            return 0
        markers = self.tail.poll().publish_timestamps()
        manifest = _read_manifest(self.run_dir)
        has_metrics = bool(list_procs(self.run_dir))
        recorded = 0
        for version in unseen:
            # With real learner metrics, wait for the marker after the atomic
            # checkpoint publish. Completion timestamps reconstruct the prefix
            # at the event itself, even across monitor delay or downtime.
            if has_metrics and version not in markers:
                continue
            observed_at = time.time()
            published_at = markers.get(version, observed_at)
            sample = {
                "published_version": version,
                "lag": _lag_at(manifest, version, published_at),
                "timestamp": published_at,
                "observed_at": observed_at,
                "source": "publish_marker" if version in markers else "checkpoint_observation",
            }
            with self.path.open("a") as stream:
                stream.write(json.dumps(sample, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            self.samples.append(sample)
            self.seen.add(version)
            recorded += 1
        return recorded

    def report(self, *, write=True):
        throughput_path = eval_dir(self.run_dir) / "liveness-throughput.json"
        try:
            windows = read_liveness_evidence(throughput_path, optional=True)
            throughput = compare_liveness_throughput(
                windows,
                eval_device=self.eval_device,
                throughput_counts=self.throughput_counts,
                training_config_hash=self.config_hash,
                eval_execution=read_eval_execution(self.run_dir),
            )
        except ValueError as exc:
            # An incompatible saved A/B must not interrupt publish-time lag monitoring.
            throughput = compare_liveness_throughput(None)
            throughput["throughput_reason"] = f"insufficient_data: {exc}"
        ordered = sorted(self.samples, key=lambda sample: sample["published_version"])
        published = schedulable_versions(self.run_dir, self.k_total)
        training_complete = self.k_total in published
        final_lag = eval_lag(self.run_dir, self.k_total)
        markers = self.tail.poll().publish_timestamps()
        breached, samples_complete = _lag_status(
            ordered, published, markers, _read_manifest(self.run_dir), self.k_total
        )
        samples_complete = samples_complete and not self.invalid_samples
        payload = {
            "constants": {
                "max_lag": LIVENESS_MAX_LAG,
                "breach_consecutive": LIVENESS_BREACH_CONSECUTIVE,
                "max_throughput_degradation": LIVENESS_MAX_THROUGHPUT_DEGRADATION,
                # Pin 11: the config-selected A/B counts, stamped beside the constants.
                "throughput_counts": self.throughput_counts,
            },
            "observation_rule": LIVENESS_OBSERVATION_RULE,
            "samples": len(self.samples),
            "invalid_lag_samples": self.invalid_samples,
            "lag_samples": ordered,
            "interval_throughput": self.tail.interval_series(),
            "lag_breached": breached if breached or samples_complete else None,
            "lag_samples_complete": samples_complete,
            "lag_bound_met": (not breached and final_lag == 0) if samples_complete else None,
            "training_complete": training_complete,
            "current_lag": final_lag,
            "final_post_training_lag": final_lag if training_complete else None,
            "caught_up": training_complete and final_lag == 0,
            **throughput,
        }
        if write:
            _atomic_write_json(eval_dir(self.run_dir) / "liveness.json", payload)
        return payload


@contextmanager
def _monitor_liveness(run_dir, k_total, poll_interval, *, eval_device=None):
    """Sample publishes on a background thread, refreshing ``liveness.json`` live.

    A sampling or report failure is logged and retried on the next tick; it
    never stops the monitor or fails the scoring run it observes.
    """
    log = logging.getLogger(__name__)
    monitor = _LivenessMonitor(run_dir, k_total, eval_device=eval_device)
    stop = threading.Event()
    failing = False
    # The monitor alone writes the report. Keep a failed refresh pending
    # even if training has already published its last checkpoint.
    report_pending = False

    def tick(force_report=False):
        nonlocal failing, report_pending
        try:
            if monitor.refresh_requested.is_set():
                monitor.refresh_requested.clear()
                report_pending = True
            if monitor.sample() or force_report:
                report_pending = True
            if report_pending:
                monitor.report()
                report_pending = False
        except Exception:
            if not failing:
                log.exception("liveness sampling failed; retrying on the next tick")
            failing = True
        else:
            failing = False

    def watch():
        while not stop.wait(max(0.01, min(poll_interval, 1.0))):
            tick()

    tick(force_report=True)
    thread = threading.Thread(target=watch, name="eval-publish-monitor", daemon=True)
    thread.start()
    try:
        yield monitor
    finally:
        stop.set()
        thread.join()
        tick(force_report=True)


@_exclusive_writer
def run_watch_loop(
    run_dir: Path | str,
    config: EvalConfig,
    profile: EvalProfile,
    game: Game,
    *,
    poll_interval: float = 1.0,
    max_idle_polls: int | None = None,
    single_pass: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    on_member_complete: Callable[[int], None] | None = None,
    execution: EvalExecution | None = None,
    worker_setup: WorkerSetup | None = None,
) -> WatchLoopResult:
    """Run the M4 watch/resume/catch-up loop over one watched run (§9; 9.2).

    Resolves ``config`` against any already-recorded launch provenance first
    (:func:`resolve_eval_launch` -- refuses on a material/protocol difference,
    exactly as a fresh process relaunch must), then repeatedly: reads the
    watched run's currently-schedulable member versions
    (:func:`schedulable_versions`); for each, registers its full required
    cell-id set in the task-5 manifest (:func:`core.eval_store.register_member`
    -- idempotent, so a member seen again on a later poll is a no-op) and plays
    every cell not yet complete, resuming a partial one at its next missing
    pair (:func:`core.eval_store.open_cell_for_write`'s own contract) rather
    than replaying it from the start. A cell already marked complete is never
    reopened, and this process is the sole writer of ``run_dir``'s eval
    manifest for the duration of the call (the m3 task-11 single-writer
    discipline, applied to the eval namespace).

    A checkpoint published to ``run_dir`` while this function was not running
    (or in between two of its polls) needs no special handling: the very next
    poll's :func:`schedulable_versions` call simply finds it on disk and
    schedules it like any other member.

    Args:
        run_dir: The watched run's root directory.
        config: This launch's resolved :class:`EvalConfig`.
        profile: The watched game's declared eval profile
            (``games.registry.build_eval_profile`` at the script layer --
            this function never imports ``games.*`` itself).
        game: The watched game's live adapter instance, matching ``profile``
            and the watched run's own encoding surface.
        poll_interval: Seconds to sleep between polls (never consulted when
            ``single_pass`` is set, and never on the final poll before
            returning for any other stop reason).
        max_idle_polls: Stop after this many consecutive polls that played no
            new pairs at all, or run indefinitely (subject to the
            all-members-complete stop condition below) when ``None``.
        single_pass: Run exactly one poll cycle and return, regardless of
            completeness -- the test-facing "process whatever is on disk right
            now, once" mode; a caller also uses two separate calls in this
            mode to model a kill/relaunch or a downtime/catch-up scenario.
        sleep: Injected sleep function (tests pass a no-op or a call-recording
            stub; production leaves this at the default, :func:`time.sleep`).
        on_member_complete: Optional report callback, called with the newest
            complete member, coalesced: at most once before each member's play
            starts and once at the end of each poll, and only when that member
            is newer than the last one successfully reported in this
            invocation -- a relaunch over ``N`` already-complete members (or
            ``N`` members finished in one downtime) costs one call, not ``N``.
            Exceptions are logged and retried at the next flush or a
            relaunch, without interrupting scoring. A caller that can tell its
            artifacts are already current (``scripts/run_eval.py`` compares the
            stored verdict's evidence fingerprint) skips the regeneration.
            With parallel workers, members are reported in ascending order
            only: a member is marked once it and every earlier schedulable
            member are complete.
        execution: How this launch plays (design doc §9 "Harness
            execution"); ``None`` is one in-process worker at torch's default
            threads. Recorded to ``eval/execution.json`` at launch
            (:func:`write_eval_execution`); never material.
        worker_setup: A picklable callable rebuilding ``(game, profile)`` in a
            spawned worker. Required for parallel and grouped play.

    Returns:
        A :class:`WatchLoopResult` summarizing the call.

    Raises:
        EvalRelaunchRefusedError: If ``config`` disagrees with already-recorded
            provenance on a material field or the protocol stamp.
        FileNotFoundError: If the watched run has no recorded ``config.json``
            or ``run_record.json`` yet (:func:`watched_k_total`,
            ``core.run_identity.read_run_record``).
        ValueError: If parallel or grouped play lacks a ``worker_setup``.
        EvalWorkerError: If a pair worker fails or dies.
    """
    execution = execution or EvalExecution()
    run_dir = Path(run_dir)
    run_id = read_run_record(run_dir).run_id
    k_total = watched_k_total(run_dir)
    if not math.isfinite(poll_interval) or poll_interval < 0:
        raise ValueError("poll_interval must be finite and non-negative")
    if max_idle_polls is not None and max_idle_polls < 1:
        raise ValueError("max_idle_polls must be positive")
    resolve_eval_launch(run_dir, config)
    ckpt_dir = checkpoint_dir(run_dir)
    candidate_fingerprint = build_fingerprint(game)
    rung_identities = _rung_identity_map(profile)
    opponents = sorted(rung_identities)
    # Verify already-complete cells too, before replacing execution.json or
    # starting a worker. Reopening pending cells alone would skip this evidence.
    published = published_eval_prefix(run_dir)
    before = load_snapshot(
        run_dir,
        validate=lambda members, headers, hashes: validate_recorded_evaluation(
            run_dir,
            members,
            headers,
            hashes,
            published=published,
            profile_opponents=opponents,
            encoding=candidate_fingerprint,
        ),
    )
    if published is not None and before.member_prefix < published[0]:
        # The exclusive preflight above verified the bytes and headers of
        # every displaced cell. Re-register them through the normal durability
        # barriers before any monitor or report observes the recovered store.
        versions = range(1, published[0] + 1)
        for version in versions:
            required = required_cell_ids(
                version,
                profile,
                versions,
                k_total,
                config.forms,
                lag_divisor=config.rung8_lag_divisor,
                earliest=config.rung8_earliest_version,
                eval_sims=config.eval_sims,
            )
            missing = [cid for cid in required if cid not in before.completed_cell_ids]
            if missing:
                register_member(run_dir, version, required)
                for cid in missing:
                    complete_cell(run_dir, cid)
    schedule = eval_schedule_path(run_dir)
    if not schedule.exists():
        _atomic_write_json(
            schedule,
            _schedule_record(run_id, k_total, config, opponents, candidate_fingerprint),
        )
    cache = _CandidateCache(
        ckpt_dir=ckpt_dir, game=game, device=config.device, eval_sims=config.eval_sims
    )

    polls = 0
    idle_polls = 0
    total_pairs_played = 0
    completed_members: set[int] = set()
    stopped_reason = "single_pass"

    with (
        _monitor_liveness(run_dir, k_total, poll_interval, eval_device=config.device) as monitor,
        _execution_pool(execution, worker_setup, ckpt_dir=ckpt_dir, config=config) as (
            pool,
            torch_threads,
        ),
    ):

        def completed(version: int) -> None:
            # Update lag even while a long report is running or no hook is installed.
            monitor.refresh_requested.set()
            if on_member_complete is not None:
                on_member_complete(version)

        reports = _ReportCoalescer(completed)
        write_eval_execution(
            run_dir,
            device=config.device,
            workers=execution.workers,
            torch_threads=torch_threads,
            pairs_per_worker=execution.pairs_per_worker,
        )
        while True:
            polls += 1
            available = schedulable_versions(run_dir, k_total)

            if pool is None:
                pairs_this_poll = _serial_poll(
                    run_dir,
                    run_id,
                    config,
                    game,
                    profile,
                    available,
                    k_total,
                    candidate_fingerprint,
                    cache,
                    rung_identities,
                    completed_members,
                    reports,
                )
            else:
                pairs_this_poll = _parallel_poll(
                    pool,
                    run_dir,
                    run_id,
                    config,
                    profile,
                    available,
                    k_total,
                    candidate_fingerprint,
                    completed_members,
                    reports,
                )

            reports.flush()
            total_pairs_played += pairs_this_poll

            if single_pass:
                break
            if len(completed_members) >= k_total:
                stopped_reason = "k_complete"
                break
            if pairs_this_poll == 0:
                idle_polls += 1
                if max_idle_polls is not None and idle_polls >= max_idle_polls:
                    stopped_reason = "idle"
                    break
            else:
                idle_polls = 0
            sleep(poll_interval)
    return WatchLoopResult(
        polls=polls,
        pairs_played=total_pairs_played,
        completed_members=tuple(sorted(completed_members)),
        stopped_reason=stopped_reason,
    )


def _serial_poll(
    run_dir: Path,
    run_id: str,
    config: EvalConfig,
    game: Game,
    profile: EvalProfile,
    available: Sequence[int],
    k_total: int,
    candidate_fingerprint: Mapping[str, Any],
    cache: _CandidateCache,
    rung_identities: Mapping[str, AgentFactory],
    completed_members: set[int],
    reports: _ReportCoalescer,
) -> int:
    """One :func:`run_watch_loop` poll played in-process, member by member.

    Args:
        run_dir: The watched run's root directory.
        run_id: The watched run's identity.
        config: This launch's resolved :class:`EvalConfig`.
        game: The live game/adapter to play on.
        profile: The watched game's declared eval profile.
        available: This poll's schedulable member versions, ascending.
        k_total: The watched run's checkpoint count *K*.
        candidate_fingerprint: The live game's artifact fingerprint.
        cache: The loop's checkpoint-load cache.
        rung_identities: Every declared network-free rung's identity -> factory.
        completed_members: The loop's complete-member set, updated in place.
        reports: The loop's report coalescer.

    Returns:
        The number of pairs newly played this poll.
    """
    played = 0
    for version in available:
        required = required_cell_ids(
            version,
            profile,
            available,
            k_total,
            config.forms,
            lag_divisor=config.rung8_lag_divisor,
            earliest=config.rung8_earliest_version,
            eval_sims=config.eval_sims,
        )
        register_member(run_dir, version, required)
        pending = [cid for cid in required if not is_cell_complete(run_dir, cid)]
        if not pending:
            completed_members.add(version)
            reports.mark(version)
            continue
        # Report the members completed so far before this one's play
        # starts -- once, however many were already complete.
        reports.flush()
        for cid in pending:
            parsed = parse_cell_id(cid)
            candidate_factory = cache.candidate_factory(version, parsed.rung)
            opponent_factory = _resolve_opponent_factory(parsed.opponent_id, rung_identities, cache)
            played += _play_pending_cell(
                run_dir,
                run_id,
                config,
                game,
                profile,
                parsed,
                candidate_factory,
                opponent_factory,
                candidate_fingerprint,
            )
        completed_members.add(version)
        reports.mark(version)
    return played


def _parallel_poll(
    pool: _PairWorkerPool | GroupedPairPool,
    run_dir: Path,
    run_id: str,
    config: EvalConfig,
    profile: EvalProfile,
    available: Sequence[int],
    k_total: int,
    candidate_fingerprint: Mapping[str, Any],
    completed_members: set[int],
    reports: _ReportCoalescer,
) -> int:
    """One :func:`run_watch_loop` poll's scheduling and play across a worker pool.

    Registers every schedulable member's required cells first, then plays all
    pending cells at once (:func:`_play_pending_parallel`). A member joins
    ``completed_members`` the moment its last cell completes; the report hook
    is marked only for the ascending prefix of complete members, so a member
    finishing ahead of an earlier one never advances the reported version
    past a gap.

    Args:
        pool: The running worker pool.
        run_dir: The watched run's root directory.
        run_id: The watched run's identity.
        config: This launch's resolved :class:`EvalConfig`.
        profile: The watched game's declared eval profile.
        available: This poll's schedulable member versions, ascending.
        k_total: The watched run's checkpoint count *K*.
        candidate_fingerprint: The live game's artifact fingerprint.
        completed_members: The loop's complete-member set, updated in place.
        reports: The loop's report coalescer.

    Returns:
        The number of pairs newly appended this poll.
    """
    outstanding: dict[int, set[str]] = {}
    pending: list[tuple[int, CellId]] = []
    for version in available:
        required = required_cell_ids(
            version,
            profile,
            available,
            k_total,
            config.forms,
            lag_divisor=config.rung8_lag_divisor,
            earliest=config.rung8_earliest_version,
            eval_sims=config.eval_sims,
        )
        register_member(run_dir, version, required)
        cells = [cid for cid in required if not is_cell_complete(run_dir, cid)]
        outstanding[version] = set(cells)
        pending.extend((version, parse_cell_id(cid)) for cid in cells)

    def settle() -> None:
        prefix = True
        for version in available:
            if outstanding[version]:
                prefix = False
                continue
            completed_members.add(version)
            if prefix:
                reports.mark(version)
        reports.flush()

    def on_cell_complete(cell_id: str) -> None:
        outstanding[parse_cell_id(cell_id).candidate_version].discard(cell_id)
        settle()

    settle()
    return _play_pending_parallel(
        pool, run_dir, run_id, config, pending, candidate_fingerprint, on_cell_complete
    )


def report_is_current(
    run_dir: Path | str,
    *,
    B: int,
    eval_seed: int | None = None,
    production_schedule: bool = True,
) -> bool:
    """Return whether the stored §1 report already reflects the current snapshot.

    True only when ``verdict.json`` was built at this ``B`` under the current
    protocol fingerprint from evidence whose fingerprint equals the current
    snapshot's. Verify both copies of the point curve and the decision
    implied by the saved intervals without repeating the bootstrap. The watch
    loop's report hook uses it to skip redundant regenerations on a relaunch.

    Args:
        run_dir: The watched run's root directory.
        B: The bootstrap replicate count the report must have been built at.
        eval_seed: If given, the stored verdict's ``bootstrap_seed`` must be
            ``bootstrap_seed(eval_seed)`` (a verdict seeded from any other
            eval seed is stale).
        production_schedule: If ``False``, a stored verdict flagged
            ``authoritative`` is stale (a reduced schedule is never
            authoritative).

    Returns:
        Whether both artifacts are current; ``False`` if either is missing or
        unreadable.
    """
    try:
        verdict = loads_unique(verdict_path(run_dir).read_text(encoding="utf-8"))
        curve = elo_curve_path(run_dir).read_bytes()
    except (FileNotFoundError, ValueError):
        return False
    if (
        not isinstance(verdict, dict)
        or verdict.get("bootstrap_b") != B
        or verdict.get("protocol_fingerprint") != protocol_fingerprint()
        or type(verdict.get("bootstrap_seed")) is not int
        or (eval_seed is not None and verdict["bootstrap_seed"] != bootstrap_seed(eval_seed))
        or verdict.get("elo_curve_fingerprint") != hashlib.sha256(curve).hexdigest()
    ):
        return False
    return report_matches_snapshot(
        load_analysis_snapshot(run_dir),
        verdict,
        curve,
        B=B,
        production_schedule=production_schedule,
    )


def eval_lag(run_dir: Path | str, k_total: int) -> int:
    """Return the harness's current backlog, in checkpoints (§9; the M5.5 liveness check).

    ``newest published member - newest snapshot-complete member``: the highest
    member version currently schedulable (:func:`schedulable_versions`,
    structurally capped at ``k_total``) minus the eval snapshot's contiguous
    complete-member prefix
    (:attr:`core.eval_store.EvalSnapshot.member_prefix` -- the identical
    boundary the §1 report's own K-set completeness gate uses, so "caught up"
    here means exactly what "the report is authoritative" means there).

    Args:
        run_dir: The watched run's root directory.
        k_total: The run's fixed, total checkpoint count *K*.

    Returns:
        The lag, in checkpoints -- ``0`` while nothing is published yet, or
        once every currently-published member is fully scored.
    """
    available = schedulable_versions(run_dir, k_total)
    newest_published = available[-1] if available else 0
    member_prefix = load_analysis_snapshot(run_dir).member_prefix
    return max(0, newest_published - member_prefix)


# --- feasibility bench (tasks/m4/009 subtask 9.3; second pass P2.6) ------------
#
# The M4 exit feasibility number behind task 1 pin 11's operational liveness
# bound: real throughput, measured against the newest published member's real
# required cells, at the configured production S and device -- never a
# synthetic stand-in network or a hand-waved sim-per-second estimate. This
# writes nothing: no cell file, no manifest entry, no provenance touch --
# ``scripts/run_eval.py --bench`` is a read-and-measure-only mode, never a
# second, parallel writer to the harness's own eval store.


@dataclass(frozen=True)
class BenchResult:
    """One ``--bench`` measurement's full, printable result (task 1 pin 11).

    Attributes:
        candidate_version: The member checkpoint benched against -- the
            newest currently schedulable version (§9's "the production S",
            benched against real, current-scale play rather than an
            arbitrary or earliest member).
        eval_sims: The rung-6/7 simulation budget *S* actually used
            (``EvalConfig.eval_sims`` -- the configured production value,
            never a reduced bench-only budget).
        device: The torch device actually used (``EvalConfig.device``).
        workers: Pair worker processes configured for this sample.
        pairs_per_worker: Maximum concurrent mirrored pairs per process.
        torch_threads: Torch intra-op threads per playing process, as torch
            reported them there.
        pairs_per_cell: The *production* pairs-per-cell value
            (``EvalConfig.pairs_per_cell``) the projection below scales by --
            never the smaller count actually sampled here.
        bench_pairs_per_cell: How many mirrored pairs were actually sampled
            per required cell during this measurement (small; a caller's own
            ``n_pairs``).
        pair_records_sha256: Digest of the sampled pair records in cell and
            pair-index order, computed after the timing window. Compare runs
            with the same checkpoints, seeds and sample size.
        cells_benched: How many cells the candidate's full required-cell set
            has (:func:`required_cell_ids`) -- every one of them sampled once
            at ``bench_pairs_per_cell`` pairs.
        games_played: Total games actually played (``2 * bench_pairs_per_cell
            * cells_benched`` -- each pair plays two seat-swapped games).
        elapsed_seconds: Total play time, from worker readiness until the
            last pair returns. Includes model loading and graph capture.
        seconds_per_game: ``elapsed_seconds / games_played`` -- wall-clock
            seconds per game across all workers, so the projection below
            measures ``workers`` rather than assuming linear scaling.
        games_per_hour: ``3600 / seconds_per_game`` (aggregate).
        games_per_checkpoint: The projected games one full required-cell set
            plays at the *production* ``pairs_per_cell`` (``cells_benched *
            pairs_per_cell * 2``) -- never the smaller sampled count.
        projected_hours_per_checkpoint: ``games_per_checkpoint *
            seconds_per_game / 3600`` -- the pin-11 feasibility number itself.
        publish_cadence_hours: The watched run's own average wall-clock-hour gap
            between consecutive published members' ``checkpoint_published``
            markers (the §1 x-axis join), or ``None`` if fewer than two
            members have published yet (an undefined cadence, never a
            fabricated ``0.0``).
        feasible: ``projected_hours_per_checkpoint <= publish_cadence_hours``,
            or ``None`` when ``publish_cadence_hours`` is itself ``None`` (an
            undefined comparison, never coerced to ``True``/``False``).
        schedule_games: Total games over the full schedule at the configured
            pairs per cell, including future historical opponents.
        peak_checkpoint_version: First member with the most scheduled games.
        peak_games_per_checkpoint: Number of games for that member. Game
            duration can vary, so it need not be the slowest member.
    """

    candidate_version: int
    eval_sims: int
    device: str
    workers: int
    torch_threads: int
    pairs_per_cell: int
    bench_pairs_per_cell: int
    cells_benched: int
    games_played: int
    elapsed_seconds: float
    seconds_per_game: float
    games_per_hour: float
    games_per_checkpoint: int
    projected_hours_per_checkpoint: float
    publish_cadence_hours: float | None
    feasible: bool | None
    pairs_per_worker: int = 1
    pair_records_sha256: str = field(kw_only=True)
    schedule_games: int = field(kw_only=True)
    peak_checkpoint_version: int = field(kw_only=True)
    peak_games_per_checkpoint: int = field(kw_only=True)

    @property
    def projected_peak_hours(self) -> float:
        """Estimate play time at the sampled rate for the largest game count."""
        return self.peak_games_per_checkpoint * self.seconds_per_game / 3600

    @property
    def peak_margin_seconds(self) -> float | None:
        """Time left at the sampled rate, before startup, contention and reports."""
        if self.publish_cadence_hours is None:
            return None
        play_seconds = self.peak_games_per_checkpoint * self.seconds_per_game
        return self.publish_cadence_hours * 3600 - play_seconds

    def to_dict(self) -> dict[str, Any]:
        """Return this result as a flat, JSON-serializable dict."""
        return {
            "candidate_version": self.candidate_version,
            "eval_sims": self.eval_sims,
            "device": self.device,
            "workers": self.workers,
            "torch_threads": self.torch_threads,
            "pairs_per_worker": self.pairs_per_worker,
            "pairs_per_cell": self.pairs_per_cell,
            "bench_pairs_per_cell": self.bench_pairs_per_cell,
            "pair_records_sha256": self.pair_records_sha256,
            "cells_benched": self.cells_benched,
            "games_played": self.games_played,
            "elapsed_seconds": self.elapsed_seconds,
            "seconds_per_game": self.seconds_per_game,
            "games_per_hour": self.games_per_hour,
            "games_per_checkpoint": self.games_per_checkpoint,
            "projected_hours_per_checkpoint": self.projected_hours_per_checkpoint,
            "publish_cadence_hours": self.publish_cadence_hours,
            "feasible": self.feasible,
            "schedule_games": self.schedule_games,
            "peak_checkpoint_version": self.peak_checkpoint_version,
            "peak_games_per_checkpoint": self.peak_games_per_checkpoint,
            "projected_peak_hours": self.projected_peak_hours,
            "peak_margin_seconds": self.peak_margin_seconds,
        }


def _publish_timestamps(run_dir: Path, k_total: int) -> dict[int, float]:
    """Join each member to its earliest durable publish event across epochs."""
    return _MetricsTail(run_dir, k_total).poll().publish_timestamps()


def _publish_cadence_hours(run_dir: Path, k_total: int) -> float | None:
    """Return the watched run's average wall-clock-hour gap between published members.

    Args:
        run_dir: The watched run's root directory.
        k_total: The run's fixed, total checkpoint count *K* -- members
            beyond it (structurally impossible) or version 0 are never part
            of this average.

    Returns:
        The mean of consecutive-member wall-clock timestamp gaps, or
        ``None`` with fewer than two points, a missing marker through
        the latest publication or a nonpositive interval.
    """
    markers = _publish_timestamps(run_dir, k_total)
    available = schedulable_versions(run_dir, k_total)
    latest = max((*available, *markers), default=0)
    if len(markers) != latest:
        # A gap spanning multiple publishes would overstate the time per member.
        return None
    timestamps = [markers[v] for v in sorted(markers)]
    gaps = [b - a for a, b in zip(timestamps, timestamps[1:], strict=False)]
    if not gaps or any(not _finite_metric(gap) or gap <= 0 for gap in gaps):
        return None
    total = sum(gaps)
    return total / len(gaps) / 3600 if _finite_metric(total) else None


def _scheduled_game_counts(
    k_total: int, config: EvalConfig, profile: EvalProfile
) -> tuple[int, ...]:
    """Count production games per member, assuming all earlier checkpoints arrive."""
    games_per_cell = 2 * config.pairs_per_cell
    counts = []
    for version in range(1, k_total + 1):
        cells = required_cell_ids(
            version,
            profile,
            range(1, version + 1),
            k_total,
            config.forms,
            lag_divisor=config.rung8_lag_divisor,
            earliest=config.rung8_earliest_version,
            eval_sims=config.eval_sims,
        )
        counts.append(len(cells) * games_per_cell)
    return tuple(counts)


def _bench_records_sha256(
    sample: Sequence[tuple[str, PairRecord]], cells: Sequence[str], n_pairs: int, eval_seed: int
) -> str:
    """Check the entire schedule and hash the same records in any execution order."""
    pairs = {(cell, record.pair_index): record for cell, record in sample}
    if len(pairs) != len(sample) or len(sample) != len(cells) * n_pairs:
        raise EvalWorkerError("missing or duplicate benchmark pairs")
    rows = []
    for cell in sorted(cells):
        seed = cell_seed(eval_seed, cell)
        for index in range(n_pairs):
            record = pairs.get((cell, index))
            if record is None or record.pair_seed != derive_seed(seed, "pair", index):
                raise EvalWorkerError(f"wrong benchmark pair for {cell!r} at index {index}")
            rows.append((cell, index, record.to_dict()))
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def bench_candidate(
    run_dir: Path | str,
    config: EvalConfig,
    profile: EvalProfile,
    game: Game,
    *,
    n_pairs: int = 1,
    execution: EvalExecution | None = None,
    worker_setup: WorkerSetup | None = None,
) -> BenchResult:
    """Measure real throughput against the newest published member (§9 pin 11).

    Plays ``n_pairs`` mirrored pairs of every cell the newest schedulable
    member currently requires (:func:`required_cell_ids`, over the exact same
    checkpoint-load cache and opponent-resolution machinery
    :func:`run_watch_loop` itself uses -- the identical real cost a live poll
    would pay), at the configured production simulation budget and device,
    and reports the measured throughput plus the projected per-checkpoint
    cost against the watched run's own publish cadence. After timing, size
    the full ladder at the same rate without loading any further checkpoints.
    This measurement writes no cell files or manifest entries.

    Args:
        run_dir: The watched run's root directory.
        config: The harness's resolved :class:`EvalConfig` (``eval_sims``,
            ``device``, and ``pairs_per_cell`` drive this measurement and its
            projection; ``forms``/``eval_seed`` select and seed the sampled
            cells exactly as a live poll would).
        profile: The watched game's declared eval profile.
        game: The watched game's live adapter instance.
        n_pairs: Mirrored pairs to sample per required cell (small; the
            *production* ``pairs_per_cell`` from ``config`` is used only for
            the projection, never actually played here).
        execution: How to play the sample (:class:`EvalExecution`); ``None``
            is one in-process worker at torch's default threads. With
            parallel play every sampled pair is queued at once, exactly as
            a live poll queues a member's pairs.
        worker_setup: A picklable ``(game, profile)`` rebuild for spawned
            workers. Required for parallel and grouped play.

    Returns:
        The measured :class:`BenchResult`.

    Raises:
        ValueError: If ``n_pairs < 1``, if no member checkpoint is
            schedulable yet (:func:`schedulable_versions`) -- there is
            nothing real to bench against -- or if parallel or grouped play
            lacks a ``worker_setup``.
        EvalWorkerError: If a pair worker fails or dies.
    """
    execution = execution or EvalExecution()
    if n_pairs < 1:
        raise ValueError(f"n_pairs must be >= 1, got {n_pairs}")
    run_dir = Path(run_dir)
    k_total = watched_k_total(run_dir)
    available = schedulable_versions(run_dir, k_total)
    if not available:
        raise ValueError(
            f"no schedulable member checkpoint under {run_dir!r} yet -- --bench needs at "
            "least one published checkpoint to measure real throughput against"
        )
    candidate_version = available[-1]
    required = required_cell_ids(
        candidate_version,
        profile,
        available,
        k_total,
        config.forms,
        lag_divisor=config.rung8_lag_divisor,
        earliest=config.rung8_earliest_version,
        eval_sims=config.eval_sims,
    )

    ckpt_dir = checkpoint_dir(run_dir)
    sample: list[tuple[str, PairRecord]] = []
    with _execution_pool(execution, worker_setup, ckpt_dir=ckpt_dir, config=config) as (
        pool,
        torch_threads,
    ):
        start = time.perf_counter()
        if pool is None:
            rung_identities = _rung_identity_map(profile)
            cache = _CandidateCache(
                ckpt_dir=ckpt_dir, game=game, device=config.device, eval_sims=config.eval_sims
            )
            for cid in required:
                parsed = parse_cell_id(cid)
                candidate_factory = cache.candidate_factory(candidate_version, parsed.rung)
                opponent_factory = _resolve_opponent_factory(
                    parsed.opponent_id, rung_identities, cache
                )
                results = play_pairs(
                    game,
                    candidate_factory,
                    opponent_factory,
                    n_pairs=n_pairs,
                    seed=cell_seed(config.eval_seed, cid),
                    opening_balancer=profile.opening_balancer,
                )
                sample.extend((cid, pair_result_to_record(pair)) for pair in results)
        else:
            for cid in required:
                for pair_index in range(n_pairs):
                    pool.submit(cid, candidate_version, pair_index)
            for _ in range(len(required) * n_pairs):
                sample.append(pool.next_pair())
        elapsed = time.perf_counter() - start

    digest = _bench_records_sha256(sample, required, n_pairs, config.eval_seed)
    games_played = 2 * len(sample)
    seconds_per_game = elapsed / games_played
    games_per_hour = 3600.0 / seconds_per_game
    cells_benched = len(required)
    games_per_checkpoint = cells_benched * config.pairs_per_cell * 2
    projected_hours_per_checkpoint = games_per_checkpoint * seconds_per_game / 3600.0

    publish_cadence_hours = _publish_cadence_hours(run_dir, k_total)
    feasible = (
        None
        if publish_cadence_hours is None
        else projected_hours_per_checkpoint <= publish_cadence_hours
    )

    scheduled = _scheduled_game_counts(k_total, config, profile)
    peak_games = max(scheduled)
    return BenchResult(
        candidate_version=candidate_version,
        eval_sims=config.eval_sims,
        device=config.device,
        workers=execution.workers,
        torch_threads=torch_threads,
        pairs_per_worker=execution.pairs_per_worker,
        pairs_per_cell=config.pairs_per_cell,
        bench_pairs_per_cell=n_pairs,
        pair_records_sha256=digest,
        cells_benched=cells_benched,
        games_played=games_played,
        elapsed_seconds=elapsed,
        seconds_per_game=seconds_per_game,
        games_per_hour=games_per_hour,
        games_per_checkpoint=games_per_checkpoint,
        projected_hours_per_checkpoint=projected_hours_per_checkpoint,
        publish_cadence_hours=publish_cadence_hours,
        feasible=feasible,
        schedule_games=sum(scheduled),
        peak_checkpoint_version=scheduled.index(peak_games) + 1,
        peak_games_per_checkpoint=peak_games,
    )
