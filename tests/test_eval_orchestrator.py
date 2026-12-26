"""The M4 eval orchestrator's config/correctness spine (design doc §9; tasks/m4/009.1).

Covers: :class:`~core.eval_run.EvalConfig`'s JSON-parse discipline, the
launch-provenance write + the relaunch guard's "no override, refuse and name
every differing field" behavior (both the config-field and the
protocol-registry-fingerprint drift paths), the membership arithmetic that
keeps ``ckpt-0.pt``/the rolling ``resume.pt`` snapshot/the ``latest`` pointer
structurally unschedulable, the cell-scheduling arithmetic against a real
game's declared eval profile, and a from-scratch stub profile proving the
mechanism never needs a ``core/`` or Blokus-specific edit to support a second
game (S2.1) -- subtask 9.1.

Subtask 9.2 (below the 9.1 section marker) covers the watch/resume/catch-up
loop itself (:func:`~core.eval_run.run_watch_loop`) against a *real*,
tiny-trunk micro-Blokus checkpoint chain: idempotent scheduling and
completion end-to-end, downtime catch-up (a member published while the loop
was not running, and one published *between* two live polls), the
``max_idle_polls``/``single_pass`` stop conditions, kill-mid-cell ->
relaunch byte-identical-cell-file equivalence, two-independent-runs
determinism, the eval-lag observable against a hand-built manifest, and
protocol asserts (no root noise, pinned sims) on the agents the loop's own
checkpoint-load cache constructs.

Subtask 9.3 (below the 9.2 section marker) covers the CLI face
(``scripts/run_eval.py``) and the milestone's own acceptance criterion: a
tiny, *real* ``scripts/run_selfplay.py`` run (genuine multiprocessing, the m3
task-12 pattern) with the eval harness running concurrently in a background
thread, driven through the exact same ``run_watch_loop``/``bench_candidate``
plumbing the script calls -- every member ending complete in the manifest,
cell files round-tripping, the §1 report artifacts appearing with `delta:
null` before the K-set completes and Delta/CI/gate present (but
`authoritative: false` at a reduced test `B`, `true` only at the pinned
production `B`) after -- plus fast, non-``slow`` unit coverage of the report
hook, the bench measurement, and the ``--report``/``--plateau``/``--bench``
CLI wiring against hand-built (no-real-play) stores, mirroring
``tests/test_eval_stats.py``'s own fixture conventions.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import pickle
import queue
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import core.eval_agents as eval_agents_module
import core.eval_protocol as eval_protocol
import core.eval_run as eval_run
import core.eval_store as eval_store
from core.agents import MobilityAgent, RandomAgent
from core.checkpoint import (
    LATEST_FILENAME,
    RESUME_FILENAME,
    build_bundle,
    write_published_checkpoint,
)
from core.eval_profile import EvalProfile
from core.eval_run import (
    RUNG8_CANDIDATE_FORM,
    BenchResult,
    EvalConfig,
    EvalRelaunchRefusedError,
    WatchLoopResult,
    _CandidateCache,
    _resolve_opponent_factory,
    agent_identity,
    bench_candidate,
    cell_seed,
    checkpoint_dir,
    eval_lag,
    load_eval_config,
    required_cell_ids,
    resolve_eval_launch,
    run_watch_loop,
    schedulable_versions,
)
from core.eval_stats import (
    PLATEAU_OUTCOME_INSUFFICIENT_DATA,
    PlateauResult,
    build_verdict,
    elo_curve_path,
    verdict_path,
)
from core.eval_store import (
    CellId,
    GameRecordSnapshot,
    PairRecord,
    append_pair_record,
    build_cell_id,
    build_header,
    cell_path,
    cells_dir,
    complete_cell,
    load_snapshot,
    open_cell_for_write,
    parse_cell_id,
    read_cell,
    register_member,
)
from core.mcts import MCTS
from core.metrics import EpochMetricsWriter
from core.network import Network, NetworkConfig
from core.observability import CHECKPOINT_PUBLISHED_KIND
from core.run_identity import (
    ENTRY_CONDITION,
    LAUNCH_SCHEMA_VERSION,
    LaunchConfig,
    RunRecord,
    compute_document_hash,
    read_stored_config,
    read_stored_config_document,
    write_provenance,
)
from core.runconfig import MICRO_RUN_CONFIG_PATH
from core.seeding import PURPOSE_EVAL, derive_seed
from core.train import make_optimizer, make_scaler
from games.blokus_duo import BlokusDuo
from games.blokus_duo.baselines import LargestPieceAgent, start_square_balancer
from games.blokus_duo.config import MICRO_CONFIG
from games.registry import build_eval_profile, build_eval_worker_setup

M4_EVAL_CONFIG_PATH = "configs/m4_eval.json"


def _make_config(run_dir: str, **overrides) -> EvalConfig:
    """A small, schema-valid :class:`EvalConfig` for tests (cheap, admissible B)."""
    fields = {
        "run_dir": run_dir,
        "pairs_per_cell": 2,
        "eval_sims": 8,
        "rung8_lag_divisor": 4,
        "rung8_earliest_version": 1,
        "forms": (5, 6, 7),
        "eval_seed": 123,
        "device": "cpu",
        "bootstrap_b": 39,  # smallest admissible B (39 mod 40 == 39).
        "schema_version": eval_run.EVAL_CONFIG_SCHEMA_VERSION,
    }
    fields.update(overrides)
    return EvalConfig(**fields)


class _StubAgent:
    """A minimal ``core.runner.AgentFactory``-shaped stand-in: no game needed.

    ``EvalProfile.rung_identity`` only ever calls ``factory(seed).name`` --
    it never plays a game -- so a fixture proving the profile mechanism is
    game-generic needs nothing more than this.
    """

    def __init__(self, name: str):
        self._name = name

    def __call__(self, seed: int):
        del seed
        return self

    @property
    def name(self) -> str:
        return self._name


# --- EvalConfig: JSON-parse discipline ------------------------------------------


def test_config_doc_agreement_with_core_eval_protocol():
    """configs/m4_eval.json's pinned values equal core.eval_protocol's registry."""
    config = load_eval_config(M4_EVAL_CONFIG_PATH)
    assert config.pairs_per_cell == eval_protocol.PAIRS_PER_CELL
    assert config.eval_sims == eval_protocol.EVAL_SIMS
    assert config.rung8_lag_divisor == eval_protocol.RUNG8_LAG_DIVISOR
    assert config.rung8_earliest_version == eval_protocol.RUNG8_EARLIEST_VERSION
    assert config.bootstrap_b == eval_protocol.BOOTSTRAP_B_PRODUCTION
    assert config.forms == (5, 6, 7)
    assert config.device == "cuda"


def test_config_eval_seed_independent_of_the_watched_run_seed():
    """The M4 harness seed must differ from configs/blokus_duo.json's run_seed."""
    config = load_eval_config(M4_EVAL_CONFIG_PATH)
    run_config = json.loads(open("configs/blokus_duo.json").read())
    assert config.eval_seed != run_config["run_seed"]


def test_eval_config_rejects_unknown_key(tmp_path):
    payload = json.loads(open(M4_EVAL_CONFIG_PATH).read())
    payload["bogus_field"] = 1
    with pytest.raises(ValueError, match="unknown config keys"):
        EvalConfig.from_dict(payload)


def test_eval_config_rejects_missing_key():
    payload = json.loads(open(M4_EVAL_CONFIG_PATH).read())
    del payload["eval_sims"]
    with pytest.raises(ValueError, match="missing config keys"):
        EvalConfig.from_dict(payload)


def test_eval_config_rejects_unrecognized_form():
    with pytest.raises(ValueError, match="unrecognized form"):
        _make_config("runs/x", forms=(5, 8))


@pytest.mark.parametrize("forms", [(5,), (6,), (5, 6)])
def test_eval_config_rejects_form_sets_without_the_reported_rung7_form(forms):
    # The §1 report is form 7's curve; without it a completed K-set would
    # reach build_verdict with an empty curve, so refuse before any play.
    with pytest.raises(ValueError, match="must include form 7"):
        _make_config("runs/x", forms=forms)


def test_eval_config_file_without_form_7_is_refused_before_launch(tmp_path):
    _build_watched_run(tmp_path / "run", k_total=1)
    payload = _eval_config(tmp_path / "run").to_dict()
    payload["forms"] = [5]
    cfg_path = tmp_path / "eval_cfg.json"
    cfg_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="must include form 7"):
        run_eval.cmd_launch(cfg_path, single_pass=True)
    assert not cells_dir(tmp_path / "run").exists()


def test_eval_config_rejects_duplicate_forms():
    with pytest.raises(ValueError, match="duplicates"):
        _make_config("runs/x", forms=(5, 5, 6))


def test_eval_config_normalizes_forms_ascending():
    config = _make_config("runs/x", forms=(7, 5, 6))
    assert config.forms == (5, 6, 7)


def test_eval_config_rejects_inadmissible_bootstrap_b():
    with pytest.raises(ValueError, match="not admissible"):
        _make_config("runs/x", bootstrap_b=100)


def test_eval_config_rejects_blank_run_dir():
    with pytest.raises(ValueError, match="run_dir"):
        _make_config("   ")


# --- launch provenance + the relaunch guard -------------------------------------


def test_resolve_eval_launch_first_time_writes_provenance(tmp_path):
    run_dir = tmp_path / "run"
    config = _make_config(str(run_dir))

    effective = resolve_eval_launch(run_dir, config)
    assert effective == config

    stored = eval_run.read_eval_provenance(run_dir)
    assert stored.config == config
    assert stored.protocol_version == eval_protocol.PROTOCOL_VERSION
    assert stored.protocol_fingerprint == eval_protocol.protocol_fingerprint()
    assert eval_run.eval_config_path(run_dir).exists()


def test_resolve_eval_launch_identical_relaunch_is_accepted(tmp_path):
    run_dir = tmp_path / "run"
    config = _make_config(str(run_dir))
    resolve_eval_launch(run_dir, config)

    # A second launch with a field-for-field identical config must not raise,
    # and must not rewrite the recorded provenance (never mutated on resume).
    before = eval_run.eval_config_path(run_dir).read_text()
    effective = resolve_eval_launch(run_dir, config)
    after = eval_run.eval_config_path(run_dir).read_text()
    assert effective == config
    assert before == after


def test_resolve_eval_launch_refuses_on_changed_sim_budget(tmp_path):
    run_dir = tmp_path / "run"
    original = _make_config(str(run_dir), eval_sims=64)
    resolve_eval_launch(run_dir, original)

    changed = dataclasses.replace(original, eval_sims=32)
    with pytest.raises(EvalRelaunchRefusedError, match="eval_sims") as excinfo:
        resolve_eval_launch(run_dir, changed)
    assert excinfo.value.config_diff == {"eval_sims": (64, 32)}
    assert excinfo.value.protocol_diff == {}


def test_resolve_eval_launch_refuses_on_changed_forms(tmp_path):
    run_dir = tmp_path / "run"
    original = _make_config(str(run_dir), forms=(5, 6, 7))
    resolve_eval_launch(run_dir, original)

    changed = dataclasses.replace(original, forms=(6, 7))
    with pytest.raises(EvalRelaunchRefusedError, match="forms"):
        resolve_eval_launch(run_dir, changed)


def test_resolve_eval_launch_refuses_on_protocol_fingerprint_drift(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    config = _make_config(str(run_dir))
    resolve_eval_launch(run_dir, config)

    # Simulate a code-level protocol change: the registry's fingerprint moved
    # even though this EvalConfig instance did not, and PROTOCOL_VERSION was
    # not bumped either (the whole point of the fingerprint: it catches drift
    # nobody remembered to also version-bump).
    monkeypatch.setattr(eval_run, "protocol_fingerprint", lambda: "deadbeef" * 8)
    with pytest.raises(EvalRelaunchRefusedError, match="protocol_fingerprint") as excinfo:
        resolve_eval_launch(run_dir, config)
    assert excinfo.value.config_diff == {}
    assert set(excinfo.value.protocol_diff) == {"protocol_fingerprint"}


def test_resolve_eval_launch_never_offers_an_override(tmp_path):
    """No parameter of any kind exists to bypass the refusal (design constraint)."""
    import inspect

    sig = inspect.signature(resolve_eval_launch)
    assert set(sig.parameters) == {"run_dir", "config"}


# --- membership arithmetic: exactly versions 1..K, on disk, right now ----------


def test_schedulable_versions_excludes_v0_snapshot_and_latest(tmp_path):
    ckpt_dir = checkpoint_dir(tmp_path)
    ckpt_dir.mkdir(parents=True)
    for name in ("ckpt-0.pt", "ckpt-1.pt", "ckpt-2.pt", RESUME_FILENAME, LATEST_FILENAME):
        (ckpt_dir / name).write_bytes(b"")

    versions = schedulable_versions(tmp_path, k_total=30)

    assert versions == (1, 2)
    assert 0 not in versions
    # The exclusion is structural, not a filter applied after the fact: the
    # planted resume/latest files are real files sitting right there on disk
    # while the returned versions tuple -- being a tuple of int -- could
    # never literally "contain" either filename in the first place.
    on_disk = {p.name for p in ckpt_dir.iterdir()}
    assert {RESUME_FILENAME, LATEST_FILENAME, "ckpt-0.pt"} <= on_disk


def test_schedulable_versions_excludes_beyond_k_total(tmp_path):
    ckpt_dir = checkpoint_dir(tmp_path)
    ckpt_dir.mkdir(parents=True)
    for v in range(1, 6):
        (ckpt_dir / f"ckpt-{v}.pt").write_bytes(b"")

    assert schedulable_versions(tmp_path, k_total=3) == (1, 2, 3)
    assert schedulable_versions(tmp_path, k_total=30) == (1, 2, 3, 4, 5)


def test_schedulable_versions_empty_checkpoint_dir(tmp_path):
    assert schedulable_versions(tmp_path, k_total=30) == ()


def test_schedulable_versions_rejects_non_positive_k_total(tmp_path):
    with pytest.raises(ValueError, match="k_total"):
        schedulable_versions(tmp_path, k_total=0)


# --- cell-scheduling arithmetic --------------------------------------------------


def test_required_cell_ids_matches_hand_built_list_for_a_mid_run_member():
    """12 form cells (3 forms x 4 rungs) + the rung-8 cells, for a mid-run member."""
    profile = build_eval_profile("blokus_duo")
    member_version = 10
    k_total = 30
    available_versions = tuple(range(1, 11))  # 1..10 published so far

    cells = required_cell_ids(member_version, profile, available_versions, k_total, forms=(5, 6, 7))

    opponent_names = ("random", "largest-piece", "mobility", "uct-rollout-v1")
    form_cells = {
        build_cell_id(member_version, form, name) for form in (5, 6, 7) for name in opponent_names
    }
    assert len(form_cells) == 12

    # lag = ceil(30 / 4) = 8; wanted = {9, 2, 1} intersected with [1, 9] and
    # the available 1..10 -- all three survive.
    rung8_cells = {
        build_cell_id(member_version, RUNG8_CANDIDATE_FORM, agent_identity(7, u)) for u in (1, 2, 9)
    }
    assert len(rung8_cells) == 3

    expected = form_cells | rung8_cells
    assert set(cells) == expected
    assert len(cells) == 15
    assert cells == sorted(cells)  # ascending, deduplicated


def test_required_cell_ids_no_rung8_cells_when_form_7_not_requested():
    profile = build_eval_profile("blokus_duo")
    cells = required_cell_ids(10, profile, tuple(range(1, 11)), k_total=30, forms=(5, 6))
    assert len(cells) == 8  # 2 forms x 4 rungs, no rung-8 category at all
    assert all(".7." not in c for c in cells)


def test_required_cell_ids_first_candidate_has_no_rung8_opponents():
    profile = build_eval_profile("blokus_duo")
    cells = required_cell_ids(1, profile, (1,), k_total=30, forms=(5, 6, 7))
    assert len(cells) == 12  # candidate 1 has no earlier version to face


def test_required_cell_ids_rejects_non_positive_member_version():
    profile = build_eval_profile("blokus_duo")
    with pytest.raises(ValueError, match="member_version"):
        required_cell_ids(0, profile, (1,), k_total=30, forms=(5,))


def test_required_cell_ids_rejects_empty_forms():
    profile = build_eval_profile("blokus_duo")
    with pytest.raises(ValueError, match="forms"):
        required_cell_ids(1, profile, (1,), k_total=30, forms=())


# --- second-game fixture (S2.1): zero orchestrator/core edits ------------------


def test_stub_profile_schedules_its_reduced_ladder_with_zero_core_edits():
    """A from-scratch, two-rung profile for a hypothetical second game.

    Neither ``core/eval_run.py``, ``core/eval_profile.py``, nor
    ``games/registry.py`` needed a single edit to support this: the whole
    fixture is built right here, and :func:`required_cell_ids` schedules it
    exactly like Blokus's real, four-rung profile above.
    """
    stub_profile = EvalProfile(
        network_free_rungs={
            1: _StubAgent("stub-random"),
            2: _StubAgent("stub-heuristic"),
        },
        opening_balancer=None,
    )
    assert stub_profile.rungs() == (1, 2)
    assert stub_profile.rung_identity(1) == "stub-random"
    assert stub_profile.rung_identity(2) == "stub-heuristic"

    # An even more reduced ladder (rung 1 only) and a single form (5): one cell.
    reduced_profile = EvalProfile(network_free_rungs={1: _StubAgent("stub-random")})
    cells = required_cell_ids(2, reduced_profile, (1, 2), k_total=2, forms=(5,))
    assert cells == [build_cell_id(2, 5, "stub-random")]

    # Both rungs, both a network-free-only form and the rung-8-eligible one.
    cells_full = required_cell_ids(2, stub_profile, (1, 2), k_total=2, forms=(5, 7))
    # lag = ceil(2 / 4) = 1; wanted = {1, 1, 1} intersected with [1, 1] -> {1}.
    expected = {
        build_cell_id(2, 5, "stub-random"),
        build_cell_id(2, 5, "stub-heuristic"),
        build_cell_id(2, 7, "stub-random"),
        build_cell_id(2, 7, "stub-heuristic"),
        build_cell_id(2, 7, agent_identity(7, 1)),
    }
    assert set(cells_full) == expected


def test_stub_profile_rung_identity_unknown_rung_raises():
    stub_profile = EvalProfile(network_free_rungs={1: _StubAgent("only-one")})
    with pytest.raises(ValueError, match="declares no network-free rung"):
        stub_profile.rung_identity(2)


def test_eval_profile_rejects_empty_rungs():
    with pytest.raises(ValueError, match="non-empty"):
        EvalProfile(network_free_rungs={})


# --- per-cell seed ----------------------------------------------------------------


def test_cell_seed_matches_derive_seed_directly():
    assert cell_seed(123, "5.7.random") == derive_seed(123, PURPOSE_EVAL, "5.7.random")


def test_cell_seed_matches_the_eval_protocol_seed_label():
    """PURPOSE_EVAL's literal value is pinned equal to the protocol registry's
    own recorded label -- the two sides of the seed-derivation shape agree by
    construction, not by two people remembering the same string.
    """
    assert PURPOSE_EVAL == eval_protocol.SEED_LABEL_EVAL


def test_cell_seed_is_a_pure_function_of_eval_seed_and_cell_id():
    a = cell_seed(1, "5.7.random")
    b = cell_seed(1, "5.7.random")
    c = cell_seed(2, "5.7.random")
    d = cell_seed(1, "5.7.mobility")
    assert a == b
    assert a != c
    assert a != d


# ==============================================================================
# 9.2: the watch/resume/catch-up loop (tasks/m4/009.2)
# ==============================================================================
#
# Real, tiny-trunk micro-Blokus checkpoints throughout, never a hand-built
# manifest standing in for actual play -- except the eval-lag golden, which is
# deliberately manifest-only: lag is defined purely in terms of schedulable
# versions and the snapshot's member prefix, neither of which needs a game
# played to test.
#
# The network-free ladder used here is deliberately *not*
# ``games.registry.build_eval_profile("blokus_duo")`` (which includes rung 4,
# ``core.uct.UCTAgent``, at its frozen 1,000-simulation-per-move budget) -- a
# fast, from-scratch 3-rung profile over the same real micro-Blokus adapter
# and baselines keeps every test here genuinely seconds-fast while still
# exercising real play through ``core.runner.play_pairs``, the real task-5
# store, and a real loaded checkpoint per candidate version.

GAME = BlokusDuo(config=MICRO_CONFIG)
FAST_PROFILE = EvalProfile(
    network_free_rungs={1: RandomAgent, 2: LargestPieceAgent, 3: MobilityAgent},
    opening_balancer=start_square_balancer,
)


def _tiny_network_config(game) -> NetworkConfig:
    """A tiny, fast-to-build ``NetworkConfig`` matching ``game``'s surface.

    Mirrors ``tests/test_eval_agents.py``'s own ``_tiny_network_config`` --
    kept local per this file's existing no-cross-test-import convention (see
    this file's helpers above, and ``tests/test_eval_stats.py``'s docstring
    for the same rule stated explicitly).
    """
    return NetworkConfig(
        input_planes=game.input_planes,
        input_shape=tuple(game.input_shape),
        policy_shape=tuple(game.policy_shape),
        trunk_blocks=1,
        trunk_channels=4,
        num_aux=len(game.value_targets.aux_names),
    )


def _write_checkpoint(ckpt_dir, game, *, version: int, seed: int):
    """Build and publish one tiny, seeded, real checkpoint for ``game``."""
    torch.manual_seed(seed)
    net = Network(_tiny_network_config(game))
    optimizer = make_optimizer(net, lr=1e-2)
    scaler = make_scaler("cpu")
    bundle = build_bundle(
        version=version,
        learner_step=0,
        game=game,
        run_config={},
        net=net,
        optimizer=optimizer,
        scaler=scaler,
        metrics={},
    )
    return write_published_checkpoint(ckpt_dir, bundle)


def _write_run_provenance(
    run_dir, *, checkpoint_count: int, eval_seed: int, run_id: str = "watched-run"
):
    """Write a real, valid watched-run ``config.json``/``run_record.json`` pair.

    Starts from the real pinned micro-Blokus run config and overrides only the
    scalars the watch loop actually reads through it (``training.
    checkpoint_count`` via ``watched_k_total``, and the run's identity via
    ``core.run_identity.read_run_record``) -- mirrors
    ``tests/test_eval_stats.py``'s ``_write_run_config`` helper (kept local,
    same convention: never imported across test files here).
    """
    raw = json.loads(MICRO_RUN_CONFIG_PATH.read_text())
    raw = {k: v for k, v in raw.items() if not k.startswith("_")}
    raw["training"] = dict(raw["training"])
    raw["training"]["checkpoint_count"] = checkpoint_count
    raw["evaluation"] = dict(raw["evaluation"])
    raw["evaluation"]["eval_seed"] = eval_seed
    raw["num_actors"] = 1
    raw["device"] = "cpu"
    raw["schema_version"] = LAUNCH_SCHEMA_VERSION
    raw["runtime"] = {
        "refresh_poll_interval": 1.0,
        "pacing_poll_interval": 1.0,
        "ceiling_poll_interval": 1.0,
    }
    launch_config = LaunchConfig.from_dict(raw)
    record = RunRecord(
        run_id=run_id, created_at="2026-01-01T00:00:00Z", entry_condition=ENTRY_CONDITION
    )
    write_provenance(run_dir, launch_config, record)


def _build_watched_run(run_dir, *, k_total: int, versions=None, eval_seed: int = 999):
    """Write real provenance plus one real tiny checkpoint per version.

    Args:
        run_dir: Root directory to build.
        k_total: The watched run's ``training.checkpoint_count``.
        versions: Which member versions to publish now (default: every one of
            ``1..k_total``) -- a caller passes a strict subset to model a
            checkpoint not yet (or no longer) published.
        eval_seed: The watched run's own recorded ``evaluation.eval_seed``
            (unrelated to, and never used as, the harness's own
            ``EvalConfig.eval_seed`` -- see :func:`_eval_config`).
    """
    _write_run_provenance(run_dir, checkpoint_count=k_total, eval_seed=eval_seed)
    ckpt_dir = checkpoint_dir(run_dir)
    for v in versions if versions is not None else range(1, k_total + 1):
        _write_checkpoint(ckpt_dir, GAME, version=v, seed=v)


def _eval_config(run_dir, **overrides) -> EvalConfig:
    """A tiny, real-play-ready :class:`EvalConfig` (2 pairs/cell, 4 sims, forms 5/6/7)."""
    fields = {"pairs_per_cell": 2, "eval_sims": 4, "forms": (5, 6, 7)}
    fields.update(overrides)
    return _make_config(str(run_dir), **fields)


def _cell_bytes(run_dir) -> dict[str, bytes]:
    """Every cell file's raw bytes under ``run_dir``, by filename."""
    return {p.name: p.read_bytes() for p in cells_dir(run_dir).iterdir()}


# --- end-to-end scheduling + play -----------------------------------------------


def test_watch_loop_schedules_and_plays_every_required_cell_in_one_pass(tmp_path):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=2)
    config = _eval_config(run_dir)

    result = run_watch_loop(run_dir, config, FAST_PROFILE, GAME, single_pass=True)

    assert isinstance(result, WatchLoopResult)
    assert result.completed_members == (1, 2)
    assert result.stopped_reason == "single_pass"
    assert result.polls == 1

    # 3 forms x 3 network-free rungs = 9 cells/member, plus member 2's one
    # rung-8 historical opponent (lag = ceil(2/4) = 1; wanted = {1,1,1} -> {1}).
    expected_cells = {
        build_cell_id(
            v, form, opp, candidate_identity=agent_identity(form, v, eval_sims=config.eval_sims)
        )
        for v in (1, 2)
        for form in (5, 6, 7)
        for opp in ("random", "largest-piece", "mobility")
    }
    expected_cells.add(
        build_cell_id(
            2,
            RUNG8_CANDIDATE_FORM,
            agent_identity(RUNG8_CANDIDATE_FORM, 1, eval_sims=config.eval_sims),
            candidate_identity=agent_identity(7, 2, eval_sims=config.eval_sims),
        )
    )

    snapshot = load_snapshot(run_dir)
    assert snapshot.completed_cell_ids == frozenset(expected_cells)
    assert snapshot.member_prefix == 2
    assert snapshot.evidence_cell_ids == snapshot.completed_cell_ids
    for cid in snapshot.evidence_cell_ids:
        header, records = read_cell(cell_path(run_dir, cid))
        parsed = parse_cell_id(cid)
        assert header.candidate_identity == agent_identity(
            parsed.rung, parsed.candidate_version, eval_sims=config.eval_sims
        )
        assert header.cell_seed == cell_seed(config.eval_seed, cid)
        assert all(
            record.pair_seed == derive_seed(header.cell_seed, "pair", record.pair_index)
            for record in records
        )
    assert result.pairs_played == len(expected_cells) * config.pairs_per_cell


@pytest.mark.parametrize("parallel", [False, True])
def test_complete_poll_reads_the_manifest_once_per_member(recovered_eval, monkeypatch, parallel):
    run_dir, config = recovered_eval
    manifest = eval_store.manifest_path(run_dir)
    before = manifest.read_bytes()
    reads = []
    read = eval_store._read_manifest

    def counted(path):
        reads.append(path)
        return read(path)

    monkeypatch.setattr(eval_store, "_read_manifest", counted)
    monkeypatch.setattr(eval_run, "_read_manifest", counted)
    reported = []
    reports = eval_run._ReportCoalescer(reported.append)
    completed = set()
    common = dict(
        run_dir=run_dir,
        run_id=eval_run.read_run_record(run_dir).run_id,
        config=config,
        profile=FAST_PROFILE,
        available=(1, 2),
        k_total=2,
        candidate_fingerprint={},
        completed_members=completed,
        reports=reports,
    )
    with eval_run._writer_lock(run_dir):
        if parallel:
            played = eval_run._parallel_poll(pool=None, **common)
        else:
            played = eval_run._serial_poll(game=GAME, cache=None, rung_identities={}, **common)
        reports.flush()
    assert played == 0 and completed == {1, 2} and reported == [2]
    assert reads == [run_dir, run_dir]
    assert manifest.read_bytes() == before


def test_watch_loop_second_pass_is_idempotent_and_plays_nothing_new(tmp_path):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=1)
    config = _eval_config(run_dir)

    result1 = run_watch_loop(run_dir, config, FAST_PROFILE, GAME, single_pass=True)
    assert result1.pairs_played > 0
    before = _cell_bytes(run_dir)

    result2 = run_watch_loop(run_dir, config, FAST_PROFILE, GAME, single_pass=True)

    assert result2.pairs_played == 0
    assert result2.completed_members == (1,)
    assert _cell_bytes(run_dir) == before


# --- downtime catch-up + continuous-polling pickup -------------------------------


def test_watch_loop_downtime_catchup_schedules_a_member_published_while_stopped(tmp_path):
    """A member published while the harness process was not running at all --
    two entirely separate calls, nothing in between -- is scheduled the next
    time it is launched (design doc §9's coupling requirement)."""
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=2, versions=[1])
    config = _eval_config(run_dir)

    result1 = run_watch_loop(run_dir, config, FAST_PROFILE, GAME, single_pass=True)
    assert result1.completed_members == (1,)

    _write_checkpoint(checkpoint_dir(run_dir), GAME, version=2, seed=2)

    result2 = run_watch_loop(run_dir, config, FAST_PROFILE, GAME, single_pass=True)
    assert result2.completed_members == (1, 2)
    assert result2.pairs_played > 0


def test_watch_loop_continuous_polling_picks_up_a_checkpoint_published_between_polls(tmp_path):
    """A member published *while the loop keeps running* -- discovered between
    two of its own polls, no relaunch involved at all."""
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=2, versions=[1])
    config = _eval_config(run_dir)
    sleep_calls: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)
        if len(sleep_calls) == 2:
            _write_checkpoint(checkpoint_dir(run_dir), GAME, version=2, seed=2)

    result = run_watch_loop(
        run_dir,
        config,
        FAST_PROFILE,
        GAME,
        poll_interval=0.0,
        max_idle_polls=5,
        sleep=fake_sleep,
    )

    # poll 1 plays v1 (not idle); poll 2 finds nothing new (idle, and the
    # injected sleep publishes v2); poll 3 plays v2 and both members are
    # complete.
    assert result.stopped_reason == "k_complete"
    assert result.completed_members == (1, 2)
    assert result.polls == 3
    assert sleep_calls == [0.0, 0.0]


def test_watch_loop_stops_after_max_idle_polls_with_no_further_checkpoints(tmp_path):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=2, versions=[1])  # v2 never appears.
    config = _eval_config(run_dir)
    sleep_calls: list[float] = []

    result = run_watch_loop(
        run_dir,
        config,
        FAST_PROFILE,
        GAME,
        poll_interval=0.0,
        max_idle_polls=2,
        sleep=sleep_calls.append,
    )

    assert result.stopped_reason == "idle"
    assert result.completed_members == (1,)
    # poll 1 plays v1 (idle resets to 0); polls 2 and 3 find nothing new
    # (idle -> 1, then 2 -> stop).
    assert result.polls == 3
    assert len(sleep_calls) == 2


# --- kill mid-cell -> relaunch equivalence, and determinism ----------------------


def test_watch_loop_kill_mid_cell_then_relaunch_matches_an_uninterrupted_run(tmp_path, monkeypatch):
    baseline_dir = tmp_path / "baseline"
    _build_watched_run(baseline_dir, k_total=1)
    run_watch_loop(baseline_dir, _eval_config(baseline_dir), FAST_PROFILE, GAME, single_pass=True)

    killed_dir = tmp_path / "killed"
    _build_watched_run(killed_dir, k_total=1)
    killed_config = _eval_config(killed_dir)

    real_append = eval_run.append_pair_record
    calls = {"n": 0}

    def flaky_append(path, record):
        calls["n"] += 1
        if calls["n"] > 3:  # cell 1 (2 pairs) fully written; cell 2's 2nd pair dies.
            raise RuntimeError("simulated kill mid-cell")
        return real_append(path, record)

    monkeypatch.setattr(eval_run, "append_pair_record", flaky_append)
    with pytest.raises(RuntimeError, match="simulated kill mid-cell"):
        run_watch_loop(killed_dir, killed_config, FAST_PROFILE, GAME, single_pass=True)
    monkeypatch.undo()  # restore the real writer before the relaunch below.

    relaunch_result = run_watch_loop(
        killed_dir, killed_config, FAST_PROFILE, GAME, single_pass=True
    )

    assert relaunch_result.completed_members == (1,)
    # The manifest's own wall-clock fields (scheduled_at/completed_at) are
    # outside this equality claim by construction: only cell files are
    # compared, and core.eval_store never writes wall-clock into a cell file.
    assert _cell_bytes(killed_dir) == _cell_bytes(baseline_dir)


def test_watch_loop_determinism_two_independent_runs_produce_byte_identical_stores(tmp_path):
    run_dir_a = tmp_path / "a"
    run_dir_b = tmp_path / "b"
    _build_watched_run(run_dir_a, k_total=1)
    _build_watched_run(run_dir_b, k_total=1)

    run_watch_loop(run_dir_a, _eval_config(run_dir_a), FAST_PROFILE, GAME, single_pass=True)
    run_watch_loop(run_dir_b, _eval_config(run_dir_b), FAST_PROFILE, GAME, single_pass=True)

    assert _cell_bytes(run_dir_a) == _cell_bytes(run_dir_b)


# --- eval lag ---------------------------------------------------------------------


def _lag_header(*, candidate_version: int, rung: int, opponent_id: str, n_pairs: int):
    return build_header(
        run_id="run",
        cell_id=CellId(candidate_version, rung, opponent_id),
        candidate_identity=agent_identity(rung, candidate_version),
        opponent_identity=opponent_id,
        # Production writers stamp S on every cell; the verdict authority gate
        # requires the key rather than defaulting a missing one.
        eval_config={"pairs_per_cell": n_pairs, "eval_sims": eval_protocol.EVAL_SIMS},
        candidate_fingerprint={"orientation_table_hash": "test"},
        cell_seed=0,
    )


def _lag_fill_and_complete(run_dir, header, scores):
    path = cell_path(run_dir, header.cell_id.to_string())
    next_index = open_cell_for_write(run_dir, header)
    for i, score in enumerate(scores, start=next_index):
        append_pair_record(
            path,
            PairRecord(
                pair_index=i,
                pair_seed=derive_seed(header.cell_seed, "pair", i),
                score_a=score,
                games=(
                    GameRecordSnapshot(plies=1, opening=0),
                    GameRecordSnapshot(plies=1, opening=0),
                ),
            ),
        )
    complete_cell(run_dir, header.cell_id.to_string())


def test_eval_lag_matches_a_hand_built_manifest_state(tmp_path):
    run_dir = tmp_path / "run"
    ckpt_dir = checkpoint_dir(run_dir)
    ckpt_dir.mkdir(parents=True)
    for v in (1, 2, 3):
        (ckpt_dir / f"ckpt-{v}.pt").write_bytes(b"")

    # Member 1: registered and fully complete.
    header1 = _lag_header(candidate_version=1, rung=5, opponent_id="random", n_pairs=2)
    register_member(run_dir, 1, [header1.cell_id.to_string()])
    _lag_fill_and_complete(run_dir, header1, [1.0, 1.0])

    # Member 2: registered but left incomplete -- breaks the contiguous prefix.
    header2 = _lag_header(candidate_version=2, rung=5, opponent_id="random", n_pairs=2)
    register_member(run_dir, 2, [header2.cell_id.to_string()])

    # Member 3: a published checkpoint file only -- never even registered.

    assert eval_lag(run_dir, k_total=3) == 2  # newest published (3) - member_prefix (1)


def test_eval_lag_is_zero_with_no_checkpoints_published(tmp_path):
    run_dir = tmp_path / "run"
    checkpoint_dir(run_dir).mkdir(parents=True)
    assert eval_lag(run_dir, k_total=5) == 0


def test_eval_lag_is_zero_once_fully_caught_up(tmp_path):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=1)
    run_watch_loop(run_dir, _eval_config(run_dir), FAST_PROFILE, GAME, single_pass=True)
    assert eval_lag(run_dir, k_total=1) == 0


# --- the checkpoint-load cache: protocol asserts + the memory stance -------------


class _RecordingMCTS(MCTS):
    """A real, unmodified ``MCTS`` that records every construction's kwargs.

    Mirrors ``tests/test_eval_agents.py``'s own ``_RecordingMCTS`` shim --
    kept local (this file's existing convention): monkeypatch
    ``core.eval_agents.MCTS`` to this class so a :class:`~core.eval_agents.SearchAgent`
    built through the loop's own cache can be white-box inspected without
    duplicating any of its construction logic.
    """

    kwargs_log: list[dict] = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _RecordingMCTS.kwargs_log.append(kwargs)


def test_candidate_cache_builds_search_agents_with_no_root_noise_and_pinned_sims(
    tmp_path, monkeypatch
):
    ckpt_dir = checkpoint_dir(tmp_path)
    _write_checkpoint(ckpt_dir, GAME, version=1, seed=1)

    _RecordingMCTS.kwargs_log = []
    monkeypatch.setattr(eval_agents_module, "MCTS", _RecordingMCTS)

    cache = _CandidateCache(ckpt_dir=ckpt_dir, game=GAME, device="cpu", eval_sims=4)
    state = GAME.initial_state()
    for form in (6, 7):
        agent = cache.candidate_factory(1, form)(seed=0)
        assert agent._sims == 4  # the harness's configured S, not EVAL_SIMS's 512 default.
        first = agent.select_action(GAME, state)
        second = agent.select_action(GAME, state)
        assert first == second  # deterministic: no root noise, no rng consumed.

    assert len(_RecordingMCTS.kwargs_log) == 4  # 2 forms x 2 select_action calls each.
    assert all(kwargs["root_noise"] is None for kwargs in _RecordingMCTS.kwargs_log)
    assert [kwargs["uniform_prior"] for kwargs in _RecordingMCTS.kwargs_log] == [
        True,
        True,
        False,
        False,
    ]


def test_candidate_cache_loads_the_checkpoint_exactly_once_per_version(tmp_path, monkeypatch):
    ckpt_dir = checkpoint_dir(tmp_path)
    _write_checkpoint(ckpt_dir, GAME, version=1, seed=1)

    real_load = eval_run.load_eval_network
    calls = {"n": 0}

    def counting_load(*args, **kwargs):
        calls["n"] += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(eval_run, "load_eval_network", counting_load)

    cache = _CandidateCache(ckpt_dir=ckpt_dir, game=GAME, device="cpu", eval_sims=4)
    cache.candidate_factory(1, 5)
    cache.candidate_factory(1, 6)
    cache.candidate_factory(1, 7)

    assert calls["n"] == 1  # loaded once for the version, shared across all 3 forms.


def test_candidate_cache_rejects_an_unrecognized_form(tmp_path):
    ckpt_dir = checkpoint_dir(tmp_path)
    _write_checkpoint(ckpt_dir, GAME, version=1, seed=1)
    cache = _CandidateCache(ckpt_dir=ckpt_dir, game=GAME, device="cpu", eval_sims=4)
    with pytest.raises(ValueError, match="form must be 5, 6, or 7"):
        cache.candidate_factory(1, 8)


def test_historical_cache_loads_the_checkpoint_exactly_once_across_requests(tmp_path, monkeypatch):
    ckpt_dir = checkpoint_dir(tmp_path)
    _write_checkpoint(ckpt_dir, GAME, version=1, seed=1)

    real_factory = eval_run.historical_opponent_factory
    calls = {"n": 0}

    def counting_factory(*args, **kwargs):
        calls["n"] += 1
        return real_factory(*args, **kwargs)

    monkeypatch.setattr(eval_run, "historical_opponent_factory", counting_factory)

    cache = _CandidateCache(ckpt_dir=ckpt_dir, game=GAME, device="cpu", eval_sims=4)
    cache.historical_factory(1)
    cache.historical_factory(1)

    assert calls["n"] == 1


def test_next_member_revalidates_a_repeated_historical_opponent(tmp_path):
    _build_watched_run(tmp_path, k_total=3)
    directory = checkpoint_dir(tmp_path)
    cache = _CandidateCache(ckpt_dir=directory, game=GAME, device="cpu", eval_sims=4)
    cache.candidate_factory(2, 7)
    historical = cache.historical_factory(1)
    assert cache.historical_factory(1) is historical

    cache.candidate_factory(3, 7)
    # An old reference held by a caller cannot substitute for the immutable
    # file when the next member faces that same opponent.
    (directory / "ckpt-1.pt").unlink()
    with pytest.raises(FileNotFoundError):
        cache.historical_factory(1)


def test_resolve_opponent_factory_resolves_a_declared_rung_identity(tmp_path):
    cache = _CandidateCache(ckpt_dir=checkpoint_dir(tmp_path), game=GAME, device="cpu", eval_sims=4)
    factory = _resolve_opponent_factory("random", {"random": RandomAgent}, cache)
    assert factory is RandomAgent


def test_resolve_opponent_factory_resolves_a_rung8_historical_identity(tmp_path):
    ckpt_dir = checkpoint_dir(tmp_path)
    _write_checkpoint(ckpt_dir, GAME, version=1, seed=1)
    cache = _CandidateCache(ckpt_dir=ckpt_dir, game=GAME, device="cpu", eval_sims=4)

    factory = _resolve_opponent_factory(
        agent_identity(RUNG8_CANDIDATE_FORM, 1, eval_sims=4), {}, cache
    )

    assert factory(seed=0).name == "rung7-v1-s4-1"


def test_resolve_opponent_factory_rejects_an_unrecognized_identity(tmp_path):
    cache = _CandidateCache(ckpt_dir=checkpoint_dir(tmp_path), game=GAME, device="cpu", eval_sims=4)
    with pytest.raises(ValueError, match="neither"):
        _resolve_opponent_factory("not-a-real-identity", {"random": RandomAgent}, cache)


def test_watch_loop_never_touches_config_json_relaunch_guard_between_polls(tmp_path):
    """The resolved config is checked once at launch, not re-checked every poll
    (:func:`resolve_eval_launch` runs before the poll loop starts, never
    inside it) -- a config mutated on disk mid-run has no effect on an
    already-running call."""
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=1)
    config = _eval_config(run_dir)
    run_watch_loop(run_dir, config, FAST_PROFILE, GAME, single_pass=True)

    stored_before = eval_run.read_eval_provenance(run_dir)
    # A second, field-for-field identical call must not touch the recorded
    # provenance file at all (never rewritten on an unchanged relaunch).
    before_bytes = eval_run.eval_config_path(run_dir).read_bytes()
    run_watch_loop(run_dir, config, FAST_PROFILE, GAME, single_pass=True)
    after_bytes = eval_run.eval_config_path(run_dir).read_bytes()

    assert before_bytes == after_bytes
    assert stored_before.config == config


def test_watch_loop_refuses_a_relaunch_with_a_changed_material_field(tmp_path):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=1)
    run_watch_loop(run_dir, _eval_config(run_dir), FAST_PROFILE, GAME, single_pass=True)

    changed_config = _eval_config(run_dir, eval_sims=64)
    with pytest.raises(EvalRelaunchRefusedError, match="eval_sims"):
        run_watch_loop(run_dir, changed_config, FAST_PROFILE, GAME, single_pass=True)


# ==============================================================================
# 9.3: the CLI face (scripts/run_eval.py) and the concurrent acceptance run
# (tasks/m4/009.3)
# ==============================================================================
#
# Two kinds of coverage, deliberately split for speed and determinism:
#
# * The **acceptance run** below (``slow``) is the milestone's own acceptance
#   criterion: a tiny, *real* ``scripts/run_selfplay.py`` run (genuine
#   multiprocessing, the m3 task-12 pattern) with the eval harness running
#   concurrently in a background thread -- membership completeness, the
#   task-5 cell round-trip, and the provisional-then-authoritative report
#   distinction, all against evidence the concurrency itself produced.
# * The **report-hook / bench / plateau / partial-cell-golden** tests further
#   below are fast and fully deterministic: they exercise the exact same
#   ``core.eval_run``/``core.eval_stats`` machinery the acceptance run and
#   ``scripts/run_eval.py`` both stand on, but over hand-built (no-real-play)
#   stores -- mirroring ``tests/test_eval_stats.py``'s own fixture
#   conventions -- rather than by trying to win a race against a second live
#   process. Nothing about the *correctness* of the report/plateau/bench
#   layer depends on a live concurrent run; only the milestone's own
#   end-to-end coupling claim does, and that is exactly what the acceptance
#   run alone is for.

ROOT = Path(__file__).resolve().parent.parent


def _load_script_module(name: str, path: Path):
    """Import a ``scripts/`` module by file path (``scripts/`` is not a package).

    Mirrors ``tests/test_run_entrypoint.py``'s own ``_load_run_selfplay``
    helper -- kept local per this file's existing no-cross-test-import
    convention.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rs = _load_script_module("run_selfplay", ROOT / "scripts" / "run_selfplay.py")
run_eval = _load_script_module("run_eval", ROOT / "scripts" / "run_eval.py")


def _selfplay_raw(tmp_path, *, checkpoint_count: int, publish_interval: int) -> dict:
    """The pinned micro-Blokus run config, tiny-fied for a bounded real run.

    Mirrors ``tests/test_run_entrypoint.py``'s own ``_base_raw`` exactly
    (``replay_warmup_positions`` kept high so the D5 replay-ratio
    ceiling/floor stays dormant, per that helper's own docstring) -- kept
    local rather than imported across test files.
    """
    raw = json.loads(MICRO_RUN_CONFIG_PATH.read_text())
    raw = {k: v for k, v in raw.items() if not k.startswith("_")}
    raw["self_play"] = {**raw["self_play"], "sims": 128}
    training = dict(raw["training"])
    training.update(
        publish_interval=publish_interval,
        checkpoint_count=checkpoint_count,
        replay_warmup_positions=10_000,
        batch_size=4,
        replay_window=2000,
        learning_rate=1e-3,
        warmup_steps=0,
        cosine_total_steps=100,
    )
    raw["training"] = training
    raw["run_dir"] = str(tmp_path / "selfplay_runs")
    raw["num_actors"] = 1
    raw["device"] = "cpu"
    raw["schema_version"] = LAUNCH_SCHEMA_VERSION
    raw["runtime"] = {
        "refresh_poll_interval": 0.02,
        "pacing_poll_interval": 0.02,
        "ceiling_poll_interval": 0.02,
    }
    return raw


def _only_run_dir(runs_root):
    dirs = list(runs_root.iterdir())
    assert len(dirs) == 1, dirs
    return dirs[0]


@pytest.mark.slow
def test_acceptance_concurrent_run_scores_every_member_end_to_end(tmp_path):
    """The milestone's own acceptance criterion (tasks/m4/009 Description):
    "a tiny end-to-end run whose §1 report computes with zero manual steps."

    A real, tiny M3 self-play run (K=2 publishes) launched with
    ``scripts/run_selfplay.py`` (genuine multiprocessing), with the eval
    harness running concurrently in a background thread over the exact
    ``core.eval_run.run_watch_loop`` plumbing ``scripts/run_eval.py`` itself
    calls. The harness's own ``on_member_complete`` hook captures a §1 report
    at the instant each member transitions to complete -- race-free by
    construction: the hook fires synchronously, before this same poll's
    ``for version in available`` loop ever reaches a later version, so the
    report captured when member 1 completes reflects *exactly* member 1's
    evidence regardless of how far training has meanwhile progressed on disk.
    """
    raw = _selfplay_raw(tmp_path, checkpoint_count=2, publish_interval=2)
    selfplay_cfg_path = tmp_path / "selfplay_cfg.json"
    selfplay_cfg_path.write_text(json.dumps(raw))
    net_config = _tiny_network_config(GAME)

    launched = rs.cmd_launch(
        selfplay_cfg_path,
        max_games_per_actor=12,
        block=False,
        now=1_700_000_000.0,
        network_config=net_config,
    )
    run_dir = _only_run_dir(tmp_path / "selfplay_runs")

    eval_config = _eval_config(
        run_dir, pairs_per_cell=2, eval_sims=4, forms=(5, 6, 7), bootstrap_b=39
    )
    eval_cfg_path = tmp_path / "eval_cfg.json"
    eval_cfg_path.write_text(json.dumps(eval_config.to_dict()))

    captured_reports: dict[int, dict] = {}
    errors: list[BaseException] = []

    def _capture_hook(version: int) -> None:
        captured_reports[version] = build_verdict(str(run_dir), B=eval_config.bootstrap_b)

    def _run_harness() -> None:
        try:
            game, profile, _ = run_eval._resolve_watched_game(str(run_dir))
            run_watch_loop(
                run_dir,
                eval_config,
                profile,
                game,
                poll_interval=0.05,
                max_idle_polls=3000,  # a generous (~150s) safety net, never expected to fire
                on_member_complete=_capture_hook,
            )
        except BaseException as exc:  # noqa: BLE001 -- surfaced on the main thread below.
            errors.append(exc)

    harness_thread = threading.Thread(target=_run_harness, daemon=True)
    harness_thread.start()
    try:
        rs.wait_for_completion(launched)
        harness_thread.join(timeout=200)
    finally:
        if harness_thread.is_alive():
            launched.shutdown()  # best-effort: never leave a live process behind on failure.

    assert not harness_thread.is_alive(), "eval harness did not finish within the test timeout"
    if errors:
        raise errors[0]

    k_total = 2
    assert set(captured_reports) == {1, 2}

    # -- membership: every member ends complete in the manifest ---------------
    snapshot = load_snapshot(run_dir)
    assert snapshot.member_prefix == k_total

    # -- cell files pass the task-5 round-trip ---------------------------------
    assert snapshot.completed_cell_ids  # non-trivial: real cells were really played
    for cell_id in sorted(snapshot.completed_cell_ids):
        header, records = read_cell(cell_path(run_dir, cell_id))
        assert header.cell_id.to_string() == cell_id
        assert len(records) == eval_config.pairs_per_cell

    # -- provisional (delta: null, no gate) before the K-set completes --------
    provisional = captured_reports[1]
    assert provisional["checkpoints_evaluated"] == 1
    assert provisional["k_target"] == k_total
    assert provisional["delta"] is None
    assert provisional["authoritative"] is False
    assert "gate" not in json.dumps(provisional["delta"])  # delta itself is just `null`

    # -- Delta/CI/gate present once the K-set completes; authoritative iff B ==
    #    the pinned production B (task 7 pin 8; the distinction this stage
    #    exists to prove) -----------------------------------------------------
    final_test_b = captured_reports[k_total]
    assert final_test_b["checkpoints_evaluated"] == k_total == final_test_b["k_target"]
    assert final_test_b["bootstrap_b"] == 39
    assert final_test_b["delta"] is not None
    assert set(final_test_b["delta"]) == {"delta_hat", "ci", "gate"}
    assert final_test_b["authoritative"] is False  # B=39, not the pinned production B

    final_production_b = build_verdict(run_dir, B=eval_protocol.BOOTSTRAP_B_PRODUCTION)
    assert final_production_b["checkpoints_evaluated"] == k_total
    assert final_production_b["bootstrap_b"] == eval_protocol.BOOTSTRAP_B_PRODUCTION
    assert final_production_b["delta"] is not None
    # Production B alone cannot certify reduced pair/search-budget evidence.
    assert final_production_b["authoritative"] is False

    assert eval_lag(run_dir, k_total) == 0

    # -- the script's own CLI wiring, smoke-level, over the same real run -----
    report_payload = run_eval.cmd_report(eval_cfg_path)
    assert report_payload["eval_lag"] == 0
    assert report_payload["verdict"]["checkpoints_evaluated"] == k_total
    assert report_payload["verdict"]["authoritative"] is False
    rendered_report = run_eval._render_report(report_payload)
    assert "authoritative: False" in rendered_report

    plateau_result = run_eval.cmd_plateau(eval_cfg_path)
    assert plateau_result.outcome == PLATEAU_OUTCOME_INSUFFICIENT_DATA  # K=2 << window M=8
    rendered_plateau = run_eval._render_plateau(plateau_result)
    assert rendered_plateau.splitlines()[0] == f"outcome: {PLATEAU_OUTCOME_INSUFFICIENT_DATA}"

    bench_result = run_eval.cmd_bench(eval_cfg_path, n_pairs=1)
    assert bench_result.candidate_version == k_total  # newest published member
    assert bench_result.games_played > 0
    assert bench_result.seconds_per_game > 0.0


# --- fast, hand-built-store coverage (mirrors tests/test_eval_stats.py's own fixtures) --


def _write_checkpoint_markers(run_dir, versions):
    """Write one ``checkpoint_published`` marker per member version.

    Mirrors ``tests/test_eval_stats.py``'s own local ``_write_checkpoint_markers``
    helper -- kept local per this file's existing no-cross-test-import
    convention. The minimal metrics fixture ``elo_curve``/``build_verdict``
    need: ``core.observability.reduce_run`` needs no GPU segments or actor
    deltas to compute ``net_evals``/``gpu_hours`` (both default to ``0.0``
    with none on disk) -- only a marker per scored member version.
    """
    learner = EpochMetricsWriter(run_dir, "learner")
    for i, version in enumerate(sorted(versions), start=1):
        learner.append(
            {
                "kind": CHECKPOINT_PUBLISHED_KIND,
                "model_version": version,
                "learner_step": 10 * i,
                "timestamp": float(i),
            }
        )


def _write_scored_member(run_dir, member_version, scores, *, opponent_id="random"):
    """Register and complete one member's single rung-7-vs-anchor cell.

    The minimal fixture ``build_verdict``/``detect_plateau`` need to fit: one
    cell connecting the candidate to ``core.eval_stats.ANCHOR_AGENT``
    (``"random"``).
    """
    header = _lag_header(
        candidate_version=member_version, rung=7, opponent_id=opponent_id, n_pairs=len(scores)
    )
    register_member(run_dir, member_version, [header.cell_id.to_string()])
    _lag_fill_and_complete(run_dir, header, scores)


def _hand_built_store(run_dir, *, checkpoint_count: int, scored_versions, eval_seed: int = 999):
    """A run directory with real provenance + a hand-built, fully-scored eval store.

    No checkpoint files, no real play -- purely for exercising the
    report/plateau layer's own reading and rendering (the acceptance run
    above is what exercises the real play path end to end).
    """
    _write_run_provenance(run_dir, checkpoint_count=checkpoint_count, eval_seed=eval_seed)
    for version in scored_versions:
        _write_scored_member(run_dir, version, [1.0, 1.5])
    _write_checkpoint_markers(run_dir, scored_versions)


def _write_eval_config_file(path, config: EvalConfig):
    path.write_text(json.dumps(config.to_dict()))
    return path


@pytest.fixture(scope="module")
def _played_store(tmp_path_factory):
    """One completed watch, copied for each independent recovery fault."""
    root = tmp_path_factory.mktemp("played")
    _build_watched_run(root, k_total=2)
    _write_checkpoint_markers(root, [1, 2])
    config = _eval_config(root, pairs_per_cell=1)
    run_watch_loop(root, config, FAST_PROFILE, GAME, single_pass=True)
    assert build_verdict(root, B=39)["checkpoints_evaluated"] == 2
    return root


@pytest.fixture
def recovered_eval(_played_store, tmp_path):
    import shutil

    root = shutil.copytree(_played_store, tmp_path / "run")
    return root, _eval_config(root, pairs_per_cell=1)


def test_recovered_eval_missing_config_cannot_reseed_or_republish(recovered_eval):
    root, config = recovered_eval
    original = verdict_path(root).read_bytes()
    path = eval_run.eval_config_path(root)
    path.unlink()
    changed = dataclasses.replace(config, eval_seed=124)

    with pytest.raises(ValueError, match="eval/config.json"):
        resolve_eval_launch(root, changed)
    with pytest.raises(ValueError, match="eval/config.json"):
        build_verdict(root, B=39)
    with pytest.raises(ValueError, match="eval/config.json"):
        run_eval.cmd_plateau(_write_eval_config_file(root / "request.json", changed))
    assert not path.exists()
    assert verdict_path(root).read_bytes() == original


@pytest.mark.parametrize("fault", ["seed", "run_id", "encoding", "settings", "history", "rung"])
def test_recovered_eval_checks_old_execution_against_one_snapshot(recovered_eval, fault):
    root, config = recovered_eval
    directory = root / "eval"
    # Simulate an older harness, whose execution predates the ladder record.
    (directory / "schedule.json").unlink(missing_ok=True)
    original = {p: p.read_bytes() for p in (verdict_path(root), elo_curve_path(root))}
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    required = manifest["members"]["2"]["required_cells"]
    if fault in ("history", "rung"):
        # Both indexes agree. One matchup is gone even if no orphan file is left.
        opponent = "rung7-v1-s4-1" if fault == "history" else "mobility"
        cid = next(c for c in required if parse_cell_id(c).opponent_id == opponent)
        required.remove(cid)
        del manifest["cells"][cid]
        path.write_text(json.dumps(manifest))
        cell_path(root, cid).unlink()
        reason = "required cells"
    elif fault == "seed":
        config = dataclasses.replace(config, eval_seed=124)
        path = eval_run.eval_config_path(root)
        path.write_text(json.dumps(dict(json.loads(path.read_text()), eval_seed=124)))
        reason = "cell_seed"
    elif fault == "run_id":
        path = root / "run_record.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), run_id="another-run")))
        reason = "run_id"
    else:
        path = cell_path(root, required[0])
        first, rest = path.read_bytes().split(b"\n", 1)
        header = json.loads(first)
        if fault == "encoding":
            header["candidate_fingerprint"]["orientation_hash"] = "drift"
            reason = "candidate_fingerprint"
        else:
            header["eval_config"]["rung8_lag_divisor"] = 5
            reason = "eval_config"
        path.write_bytes(json.dumps(header).encode() + b"\n" + rest)

    request = _write_eval_config_file(root / "request.json", config)
    cells = _cell_bytes(root)
    execution = eval_run.eval_execution_path(root).read_bytes()
    for check in (
        lambda: run_eval.cmd_report(request),
        lambda: run_eval.cmd_plateau(request),
        lambda: build_verdict(root, B=39),
        lambda: eval_lag(root, 2),
        lambda: run_watch_loop(root, config, FAST_PROFILE, GAME, single_pass=True),
    ):
        with pytest.raises(ValueError, match=reason):
            check()
    assert not (directory / "schedule.json").exists()
    assert eval_run.eval_execution_path(root).read_bytes() == execution
    assert _cell_bytes(root) == cells
    assert all(p.read_bytes() == data for p, data in original.items())


def test_recovered_eval_checks_whole_ladder_even_when_every_occurrence_is_lost(recovered_eval):
    root, _ = recovered_eval
    path = root / "eval" / "manifest.json"
    manifest = json.loads(path.read_text())
    for member in manifest["members"].values():
        required = member["required_cells"]
        for cid in list(required):
            if parse_cell_id(cid).opponent_id == "mobility":
                required.remove(cid)
                del manifest["cells"][cid]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="required cells"):
        build_verdict(root, B=39)


@pytest.mark.parametrize("fault", ["device", "K", "digest", "names", "version"])
def test_recovered_eval_rejects_drift_outside_the_cell_header(recovered_eval, fault):
    root, _ = recovered_eval
    schedule = root / "eval" / "schedule.json"
    original = verdict_path(root).read_bytes()
    if fault == "device":
        path = eval_run.eval_config_path(root)
        path.write_text(json.dumps(dict(json.loads(path.read_text()), device="cuda")))
    elif fault == "K":
        path = root / "config.json"
        data = json.loads(path.read_text())
        data["training"]["checkpoint_count"] += 1
        path.write_text(json.dumps(data))
    else:
        data = json.loads(schedule.read_text())
        if fault == "digest":
            data["sha256"] = "0" * 64
        elif fault == "version":
            data["schema_version"] = True
        else:
            data["opponents"] = []
        schedule.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="eval/schedule.json"):
        build_verdict(root, B=39)
    assert verdict_path(root).read_bytes() == original


def test_recovered_eval_validates_profile_before_play_even_without_a_member(tmp_path):
    _build_watched_run(tmp_path, k_total=2, versions=[])
    config = _eval_config(tmp_path)
    run_watch_loop(tmp_path, config, FAST_PROFILE, GAME, single_pass=True)
    other = EvalProfile(network_free_rungs={1: RandomAgent})
    with pytest.raises(ValueError, match="opponents"):
        run_watch_loop(tmp_path, config, other, GAME, single_pass=True)


@pytest.fixture(params=["manifest", "member", "earlier member", "status"])
def missing_bookkeeping(recovered_eval, request):
    root, config = recovered_eval
    manifest = eval_store.manifest_path(root)
    loss = request.param
    if loss == "manifest":
        manifest.unlink()
    else:
        data = json.loads(manifest.read_bytes())
        version = "1" if loss == "earlier member" else "2"
        if loss == "status":
            for cid in data["members"][version]["required_cells"][:2]:
                data["cells"][cid].update(status="scheduled", completed_at=None)
        else:
            for cid in data["members"].pop(version)["required_cells"]:
                del data["cells"][cid]
        manifest.write_text(json.dumps(data))
    return root, config, loss


def test_published_prefix_survives_missing_bookkeeping(missing_bookkeeping, monkeypatch):
    root, config, loss = missing_bookkeeping
    before = verdict_path(root).read_bytes()
    original = _cell_bytes(root)
    # Without member 1 the historical opponent on member 2 is also unverifiable.
    reason = "inconsistent required cells" if loss == "earlier member" else "published"
    with pytest.raises(ValueError, match=reason):
        build_verdict(root, B=39)
    assert verdict_path(root).read_bytes() == before
    # Under the exclusive writer lock, the original files prove their
    # contents. Re-registration needs no games and preserves the fingerprint.
    # Liveness and report hooks must not see the transiently shorter prefix.
    monitor = eval_run._monitor_liveness
    writes = []
    publish = eval_store._atomic_write_manifest

    def checked_publish(run_dir, manifest):
        assert all(row["status"] == "complete" for row in manifest["cells"].values())
        writes.append(run_dir)
        publish(run_dir, manifest)

    def checked_monitor(*args, **kwargs):
        assert eval_run.load_analysis_snapshot(root).member_prefix == 2
        return monitor(*args, **kwargs)

    monkeypatch.setattr(eval_run, "_monitor_liveness", checked_monitor)
    monkeypatch.setattr(eval_store, "_atomic_write_manifest", checked_publish)
    result = run_watch_loop(root, config, FAST_PROFILE, GAME, single_pass=True)
    assert writes == [root]
    assert result.pairs_played == 0 and result.completed_members == (1, 2)
    assert _cell_bytes(root) == original
    assert eval_run.report_is_current(root, B=39)
    assert build_verdict(root, B=39)["checkpoints_evaluated"] == 2
    assert verdict_path(root).read_bytes() == before


def test_published_prefix_recovery_is_atomic_on_sync_failure(missing_bookkeeping, monkeypatch):
    """An interrupted recovery must expose the previous manifest or the whole prefix."""
    root, config, _ = missing_bookkeeping
    path = eval_store.manifest_path(root)
    cells = _cell_bytes(root)
    verdict = verdict_path(root).read_bytes()
    execution = eval_run.eval_execution_path(root).read_bytes()
    before = path.read_bytes() if path.exists() else None
    synced = []
    sync = eval_store._fsync_file

    def fail_second_cell(file):
        if file.parent == cells_dir(root):
            synced.append(file)
            if len(synced) == 2:
                raise OSError("simulated interruption during recovery")
        sync(file)

    with monkeypatch.context() as m:
        m.setattr(eval_store, "_fsync_file", fail_second_cell)
        with pytest.raises(OSError, match="simulated interruption"):
            run_watch_loop(root, config, FAST_PROFILE, GAME, single_pass=True)

    assert len(synced) == 2
    assert (path.read_bytes() if path.exists() else None) == before
    assert not list(path.parent.glob("manifest.json.tmp-*"))
    assert eval_run.eval_execution_path(root).read_bytes() == execution
    assert verdict_path(root).read_bytes() == verdict
    assert _cell_bytes(root) == cells
    assert run_watch_loop(root, config, FAST_PROFILE, GAME, single_pass=True).pairs_played == 0
    restored = json.loads(path.read_bytes())
    surviving = json.loads(before)["cells"] if before else {}
    for cid, entry in surviving.items():
        if entry["status"] == "complete":
            assert restored["cells"][cid] == entry
        else:
            assert restored["cells"][cid]["scheduled_at"] == entry["scheduled_at"]
    assert eval_run.report_is_current(root, B=39)
    assert verdict_path(root).read_bytes() == verdict
    assert _cell_bytes(root) == cells


def test_recovery_leaves_unpublished_work_for_the_next_poll(recovered_eval, monkeypatch):
    root, config = recovered_eval
    manifest = eval_store.manifest_path(root)
    data = json.loads(manifest.read_bytes())
    future = data["members"]["2"]["required_cells"]
    pending = future[0]
    data["cells"][pending].update(status="scheduled", completed_at=None)
    manifest.write_text(json.dumps(data))
    # Only member 1 has a report. A full pair file for a future member
    # still needs to go through normal completion on the next poll.
    verdict_path(root).unlink()
    assert build_verdict(root, B=39)["checkpoints_evaluated"] == 1
    for cid in data["members"].pop("1")["required_cells"]:
        del data["cells"][cid]
    manifest.write_text(json.dumps(data))
    original = _cell_bytes(root)
    monitor = eval_run._monitor_liveness
    seen = []

    def check_boundary(*args, **kwargs):
        restored = json.loads(manifest.read_bytes())
        assert {cid: restored["cells"][cid] for cid in future} == data["cells"]
        seen.append(load_snapshot(root).member_prefix)
        return monitor(*args, **kwargs)

    monkeypatch.setattr(eval_run, "_monitor_liveness", check_boundary)
    result = run_watch_loop(root, config, FAST_PROFILE, GAME, single_pass=True)
    assert seen == [1]
    assert result.pairs_played == 0 and result.completed_members == (1, 2)
    assert load_snapshot(root).member_prefix == 2
    assert _cell_bytes(root) == original


def test_recovery_syncs_a_visible_replacement_before_monitoring(recovered_eval, monkeypatch):
    root, config = recovered_eval
    path = eval_store.manifest_path(root)
    expected = load_snapshot(root)
    execution = eval_run.eval_execution_path(root).read_bytes()
    path.unlink()
    sync_file, sync_dir = eval_store._fsync_file, eval_store._fsync_directory
    synced = []

    def track_file(file):
        sync_file(file)
        synced.append(file)

    def interrupt_after_replace(directory):
        if directory == path.parent and path.exists():
            raise OSError("simulated interruption after replacement")
        sync_dir(directory)
        synced.append(directory)

    monkeypatch.setattr(eval_store, "_fsync_file", track_file)
    with monkeypatch.context() as m:
        m.setattr(eval_store, "_fsync_directory", interrupt_after_replace)
        with pytest.raises(OSError, match="simulated interruption"):
            run_watch_loop(root, config, FAST_PROFILE, GAME, single_pass=True)
    assert eval_run.eval_execution_path(root).read_bytes() == execution
    assert load_snapshot(root) == expected
    assert {cell_path(root, cid) for cid in expected.completed_cell_ids} <= set(
        synced[: synced.index(cells_dir(root))]
    )
    recovered = path.read_bytes()
    synced.clear()
    monitor = eval_run._monitor_liveness

    def track_dir(directory):
        sync_dir(directory)
        synced.append(directory)

    def checked_monitor(*args, **kwargs):
        assert path.parent in synced[synced.index(path) + 1 :]
        return monitor(*args, **kwargs)

    monkeypatch.setattr(eval_store, "_fsync_directory", track_dir)
    monkeypatch.setattr(eval_run, "_monitor_liveness", checked_monitor)
    assert run_watch_loop(root, config, FAST_PROFILE, GAME, single_pass=True).pairs_played == 0
    assert path.read_bytes() == recovered


@pytest.mark.parametrize("loss", ["gone", "score", "displaced score"])
def test_published_prefix_cannot_silently_replace_game_bytes(recovered_eval, loss):
    root, config = recovered_eval
    before = verdict_path(root).read_bytes()
    path = root / "eval" / "manifest.json"
    data = json.loads(path.read_text())
    cid = data["members"]["1"]["required_cells"][0]
    file = cell_path(root, cid)
    if loss != "score":
        path.unlink()
    if loss == "gone":
        file.unlink()
    else:
        header, pair = file.read_bytes().splitlines()
        record = json.loads(pair)
        record["score_a"] = 1.0 if record["score_a"] != 1.0 else 0.0
        file.write_bytes(header + b"\n" + json.dumps(record).encode() + b"\n")
        read_cell(file)  # still a structurally valid record with a plausible result

    cells = _cell_bytes(root)
    with pytest.raises(ValueError, match="published"):
        build_verdict(root, B=39)
    with pytest.raises(ValueError, match="published"):
        run_watch_loop(root, config, FAST_PROFILE, GAME, single_pass=True)
    assert path.exists() == (loss == "score")
    assert verdict_path(root).read_bytes() == before
    assert _cell_bytes(root) == cells


def test_published_prefix_checks_displaced_legacy_headers_before_adoption(recovered_eval):
    root, config = recovered_eval
    directory = root / "eval"
    (directory / "manifest.json").unlink()
    (directory / "schedule.json").unlink()
    recorded = directory / "config.json"
    recorded.write_text(json.dumps(dict(json.loads(recorded.read_text()), eval_seed=124)))
    execution = (directory / "execution.json").read_bytes()
    with pytest.raises(ValueError, match="cell_seed"):
        run_watch_loop(
            root, dataclasses.replace(config, eval_seed=124), FAST_PROFILE, GAME, single_pass=True
        )
    assert (directory / "execution.json").read_bytes() == execution
    assert not (directory / "schedule.json").exists()
    assert not (directory / "manifest.json").exists()


@pytest.mark.parametrize("damage", ["missing", "changed", "wrong name"])
def test_relaunch_rebuilds_an_unverifiable_curve_without_playing_again(tmp_path, damage):
    _build_watched_run(tmp_path, k_total=1)
    _write_checkpoint_markers(tmp_path, [1])
    config = _eval_config(tmp_path, forms=(7,), bootstrap_b=39)
    request = _write_eval_config_file(tmp_path / "request.json", config)
    run_eval.cmd_launch(request, single_pass=True)
    path = verdict_path(tmp_path)
    original = path.read_bytes()
    verdict = json.loads(original)
    artifact = path.parent / verdict["elo_curve_artifact"]
    curve = elo_curve_path(tmp_path).read_bytes()
    cells = _cell_bytes(tmp_path)
    assert artifact.read_bytes() == curve
    if damage == "missing":
        artifact.unlink()
    elif damage == "changed":
        artifact.write_bytes(curve + b" ")
    else:
        path.write_text(json.dumps(dict(verdict, elo_curve_artifact="../elo_curve.json")))

    assert not eval_run.report_is_current(tmp_path, B=39)
    assert run_eval.cmd_launch(request, single_pass=True).pairs_played == 0
    assert _cell_bytes(tmp_path) == cells
    assert path.read_bytes() == original
    assert artifact.read_bytes() == elo_curve_path(tmp_path).read_bytes() == curve
    assert eval_run.report_is_current(tmp_path, B=39)


@pytest.mark.parametrize(
    "fault",
    [
        "ambiguous authority",
        "ambiguous delta",
        "provisional",
        "prefix",
        "missing delta",
        "gate",
        "point",
        "interval",
        "trend",
        "protocol",
    ],
)
def test_reuse_checks_the_stored_decision_without_resampling(recovered_eval, monkeypatch, fault):
    import core.eval_artifacts as artifacts

    root, config = recovered_eval

    def unexpected(*args, **kwargs):
        pytest.fail("the reuse check must not run the bootstrap")

    monkeypatch.setattr(artifacts, "bootstrap_replicates", unexpected)
    assert eval_run.report_is_current(root, B=39, eval_seed=config.eval_seed)
    path = verdict_path(root)
    source = path.read_bytes()
    v = json.loads(source)
    assert v["delta"] is not None and v["authoritative"] is False
    if fault == "ambiguous authority":
        bad = b'{"authoritativ\\u0065":true,' + source[1:]
    elif fault == "ambiguous delta":
        bad = source.replace(b'"delta_hat":', b'"delta_hat":123,"delta_hat":')
    else:
        if fault == "provisional":
            v["authoritative"] = True
        elif fault == "prefix":
            v["checkpoints_evaluated"] -= 1
        elif fault == "missing delta":
            del v["delta"]
        elif fault == "gate":
            v["delta"]["gate"] = not v["delta"]["gate"]
        elif fault == "point":
            v["per_checkpoint"][0]["elo"] += 100
        elif fault == "interval":
            v["per_checkpoint"][0]["ci"] = [1.0, -1.0]
        elif fault == "trend":
            v["mann_kendall"]["n"] += 1
        else:
            v["protocol_version"] += 1
        bad = json.dumps(v).encode()
    assert bad != source
    path.write_bytes(bad)
    assert not eval_run.report_is_current(root, B=39, eval_seed=config.eval_seed)
    assert path.read_bytes() == bad


def test_current_report_cannot_expose_a_partial_contrast(tmp_path):
    _hand_built_store(tmp_path, checkpoint_count=6, scored_versions=[1, 2])
    v = build_verdict(tmp_path, B=39)
    assert v["delta"] is None
    assert eval_run.report_is_current(tmp_path, B=39)
    v["delta"] = {"delta_hat": 10.0, "ci": [1.0, 20.0], "gate": True}
    verdict_path(tmp_path).write_text(json.dumps(v))
    assert not eval_run.report_is_current(tmp_path, B=39)


@pytest.mark.parametrize("record", ["request", "config", "schedule"])
def test_ambiguous_evaluation_inputs_cannot_be_used_on_restart(recovered_eval, record):
    root, config = recovered_eval
    request = _write_eval_config_file(root / "request.json", config)
    path = request if record == "request" else root / "eval" / f"{record}.json"
    key = "opponents" if record == "schedule" else "eval_seed"
    raw = path.read_bytes()
    ambiguous = b'{"' + key.encode() + b'":null,' + raw[1:]
    path.write_bytes(ambiguous)
    cells = _cell_bytes(root)
    before = verdict_path(root).read_bytes()
    with pytest.raises(ValueError, match=f"duplicate field '{key}'"):
        if record == "request":
            load_eval_config(request)
        else:
            run_watch_loop(root, config, FAST_PROFILE, GAME, single_pass=True)
    assert path.read_bytes() == ambiguous and _cell_bytes(root) == cells
    assert verdict_path(root).read_bytes() == before


@pytest.mark.parametrize("fault", ["missing", "changed", "wrong name"])
def test_broken_archive_cannot_hide_a_changed_game(recovered_eval, fault):
    root, config = recovered_eval
    path = verdict_path(root)
    v = json.loads(path.read_bytes())
    archived = path.parent / v["elo_curve_artifact"]
    if fault == "missing":
        archived.unlink()
    elif fault == "changed":
        archived.write_bytes(b"{}")
    else:
        path.write_text(json.dumps(dict(v, elo_curve_artifact="unknown.json")))
    # The shared curve still matches the published digest. A syntactically
    # valid edit to a completed pair must not become a new baseline.
    cid = min(load_snapshot(root).evidence_cell_ids)
    cell = cell_path(root, cid)
    header, pair = cell.read_bytes().splitlines()
    row = json.loads(pair)
    row["score_a"] = 1.0 if row["score_a"] != 1.0 else 0.0
    cell.write_bytes(header + b"\n" + json.dumps(row).encode() + b"\n")
    before = path.read_bytes(), _cell_bytes(root)
    with pytest.raises(ValueError, match="published"):
        build_verdict(root, B=39)
    with pytest.raises(ValueError, match="published"):
        run_watch_loop(root, config, FAST_PROFILE, GAME, single_pass=True)
    assert (path.read_bytes(), _cell_bytes(root)) == before


def test_published_prefix_allows_rebuilding_a_broken_report(recovered_eval):
    root, _ = recovered_eval
    path = verdict_path(root)
    original = path.read_bytes()
    path.write_text("{")
    assert build_verdict(root, B=39)["checkpoints_evaluated"] == 2
    assert path.read_bytes() == original
    # An unsupported checkpoint count in a broken report cannot overrule
    # a complete schedule and its actual content-addressed curve.
    path.write_text(json.dumps(dict(json.loads(original), checkpoints_evaluated=100)))
    assert build_verdict(root, B=39)["checkpoints_evaluated"] == 2
    assert path.read_bytes() == original


def test_published_prefix_can_grow_but_cannot_change_during_growth(tmp_path):
    root = tmp_path / "run"
    _build_watched_run(root, k_total=2, versions=[1])
    _write_checkpoint_markers(root, [1, 2])
    config = _eval_config(root, pairs_per_cell=1)
    run_watch_loop(root, config, FAST_PROFILE, GAME, single_pass=True)
    assert build_verdict(root, B=39)["checkpoints_evaluated"] == 1
    _write_checkpoint(checkpoint_dir(root), GAME, version=2, seed=2)
    run_watch_loop(root, config, FAST_PROFILE, GAME, single_pass=True)
    cid = next(
        c for c in load_snapshot(root).evidence_cell_ids if parse_cell_id(c).candidate_version == 1
    )
    path = cell_path(root, cid)
    raw = path.read_bytes()
    path.write_bytes(b" " + raw)  # identical parsed header, different evidence bytes
    with pytest.raises(ValueError, match="published"):
        build_verdict(root, B=39)
    path.write_bytes(raw)
    assert build_verdict(root, B=39)["checkpoints_evaluated"] == 2


def test_recovered_eval_valid_legacy_restart_preserves_evidence_and_records_ladder(recovered_eval):
    root, config = recovered_eval
    path = root / "eval" / "schedule.json"
    original = path.read_bytes()
    path.unlink()
    before = verdict_path(root).read_bytes()
    assert build_verdict(root, B=39)["checkpoints_evaluated"] == 2
    assert not path.exists()  # a report cannot adopt or change a schedule
    result = run_watch_loop(root, config, FAST_PROFILE, GAME, single_pass=True)
    assert result.pairs_played == 0
    assert path.read_bytes() == original
    assert eval_run.report_is_current(root, B=39, eval_seed=config.eval_seed)
    assert verdict_path(root).read_bytes() == before


# --- run_watch_loop's report-hook seam -------------------------------------------


def test_on_member_complete_fires_once_per_played_member_and_coalesces_relaunch(tmp_path):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=2)
    config = _eval_config(run_dir)
    calls: list[int] = []

    # Member 1 is reported before member 2's play starts, member 2 at poll end.
    run_watch_loop(
        run_dir, config, FAST_PROFILE, GAME, single_pass=True, on_member_complete=calls.append
    )
    assert calls == [1, 2]

    # A relaunch over already-complete members regenerates once, for the
    # newest one, not once per member (re-review N1).
    calls.clear()
    run_watch_loop(
        run_dir, config, FAST_PROFILE, GAME, single_pass=True, on_member_complete=calls.append
    )
    assert calls == [2]


def _assert_report_lock_held(run_dir) -> None:
    import fcntl

    with (eval_run.eval_dir(run_dir) / ".report.lock").open("a+") as probe:
        with pytest.raises(BlockingIOError):
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize(
    ("workers", "budget", "expected"), [(1, 1999, 1), (2, 1999, 2), (8, 1999, 4), (3, 39, 1)]
)
def test_live_report_caps_fit_processes_and_keeps_small_reports_serial(
    tmp_path, monkeypatch, workers, budget, expected
):
    _build_watched_run(tmp_path, k_total=1)
    cfg = _eval_config(tmp_path, forms=(7,), bootstrap_b=budget)
    config_path = _write_eval_config_file(tmp_path / "eval.json", cfg)
    calls = []

    def launch(*args, **kwargs):
        kwargs["on_member_complete"](1)

    def capture(*args, **kwargs):
        _assert_report_lock_held(tmp_path)
        calls.append(kwargs["bootstrap_workers"])
        return {"authoritative": False}

    monkeypatch.setattr(run_eval, "run_watch_loop", launch)
    monkeypatch.setattr(run_eval, "report_is_current", lambda *args, **kwargs: False)
    monkeypatch.setattr(run_eval, "build_verdict", capture)
    run_eval.cmd_launch(config_path, execution=eval_run.EvalExecution(workers=workers))
    run_eval.cmd_report(config_path)
    assert calls == [expected, 1]


def test_live_hook_and_manual_report_both_publish_under_the_report_lock(tmp_path, monkeypatch):
    # Codex round 2: a manual --report interleaved with the live hook could
    # pair one snapshot's statistics with another's curve fingerprint. Every
    # build_verdict call (snapshot load -> curve write -> hash -> verdict
    # write) must run while the shared report lock is held.
    _build_watched_run(tmp_path, k_total=1)
    _write_checkpoint_markers(tmp_path, [1])
    config = _eval_config(tmp_path, forms=(7,), bootstrap_b=39)
    config_path = _write_eval_config_file(tmp_path / "eval.json", config)
    real_build = run_eval.build_verdict
    builds = []

    def checking_build(*args, **kwargs):
        _assert_report_lock_held(tmp_path)
        builds.append(1)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(run_eval, "build_verdict", checking_build)
    run_eval.cmd_launch(config_path, single_pass=True)
    run_eval.cmd_report(config_path)
    assert len(builds) == 2


def test_manual_report_waits_for_an_in_flight_report_transaction(tmp_path):
    _build_watched_run(tmp_path, k_total=1)
    _write_checkpoint_markers(tmp_path, [1])
    config = _eval_config(tmp_path, forms=(7,), bootstrap_b=39)
    config_path = _write_eval_config_file(tmp_path / "eval.json", config)
    run_watch_loop(tmp_path, config, FAST_PROFILE, GAME, single_pass=True)
    results = []
    with eval_run.report_lock(tmp_path):
        worker = threading.Thread(target=lambda: results.append(run_eval.cmd_report(config_path)))
        worker.start()
        worker.join(timeout=0.5)
        assert worker.is_alive()
        assert not verdict_path(tmp_path).exists()
    worker.join(timeout=60)
    assert not worker.is_alive()
    assert results[0]["verdict"]["checkpoints_evaluated"] == 1
    assert verdict_path(tmp_path).exists()


def test_report_lock_never_creates_a_missing_run_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        with eval_run.report_lock(tmp_path / "typo"):
            pass
    assert not (tmp_path / "typo").exists()


def test_relaunch_over_k_complete_members_builds_no_redundant_verdicts(tmp_path, monkeypatch):
    _build_watched_run(tmp_path, k_total=3)
    _write_checkpoint_markers(tmp_path, [1, 2, 3])
    config = _eval_config(tmp_path, forms=(7,), bootstrap_b=39)
    config_path = _write_eval_config_file(tmp_path / "eval.json", config)
    builds = []
    real_build = run_eval.build_verdict

    def counting_build(*args, **kwargs):
        builds.append(1)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(run_eval, "build_verdict", counting_build)
    run_eval.cmd_launch(config_path, single_pass=True)
    assert len(builds) == 3  # one per member actually played
    builds.clear()
    run_eval.cmd_launch(config_path, single_pass=True)
    assert builds == []  # nothing new to report: the stored verdict is current
    assert eval_run.report_is_current(tmp_path, B=39)
    assert not eval_run.report_is_current(tmp_path, B=79)


def test_run_watch_loop_defaults_to_no_hook_at_all(tmp_path):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=1)
    result = run_watch_loop(run_dir, _eval_config(run_dir), FAST_PROFILE, GAME, single_pass=True)
    assert result.completed_members == (1,)  # no TypeError, no hook required


# --- bench_candidate / --bench -----------------------------------------------------


def test_bench_candidate_measures_the_newest_published_member(tmp_path):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=2)  # real provenance + two real checkpoints
    config = _eval_config(run_dir, pairs_per_cell=3)

    result = bench_candidate(run_dir, config, FAST_PROFILE, GAME, n_pairs=1)

    assert isinstance(result, BenchResult)
    assert result.candidate_version == 2  # newest schedulable, not the earliest
    assert result.eval_sims == config.eval_sims
    assert result.device == config.device
    assert result.pairs_per_cell == config.pairs_per_cell
    assert result.bench_pairs_per_cell == 1
    assert result.cells_benched > 0
    assert result.games_played == result.cells_benched * 1 * 2
    assert result.elapsed_seconds > 0.0
    assert result.seconds_per_game == pytest.approx(result.elapsed_seconds / result.games_played)
    assert result.games_per_hour == pytest.approx(3600.0 / result.seconds_per_game)
    assert result.games_per_checkpoint == result.cells_benched * config.pairs_per_cell * 2
    assert result.projected_hours_per_checkpoint == pytest.approx(
        result.games_per_checkpoint * result.seconds_per_game / 3600.0
    )
    # No metrics markers exist at all in this fixture -- an undefined cadence,
    # never a fabricated 0.0, and therefore an undefined feasibility verdict.
    assert result.publish_cadence_hours is None
    assert result.feasible is None


def test_bench_sizes_every_production_member_without_loading_unpublished_models():
    config = load_eval_config(M4_EVAL_CONFIG_PATH)
    profile = build_eval_profile("blokus_duo")

    games = eval_run._scheduled_game_counts(30, config, profile)

    assert games == (576, 624) + (672,) * 7 + (720,) * 21
    assert sum(games) == 21_024


def test_bench_schedule_uses_configured_history_even_when_the_last_member_is_smaller(tmp_path):
    config = _eval_config(
        tmp_path, forms=(7,), pairs_per_cell=3, rung8_lag_divisor=2, rung8_earliest_version=3
    )

    # At member 6 the lagged opponent and the fixed opponent both name member 3.
    games = eval_run._scheduled_game_counts(6, config, FAST_PROFILE)

    assert games == (18, 24, 24, 30, 36, 30)


@pytest.mark.parametrize("interval", [533, 576, 600, None])
def test_bench_distinguishes_sampled_member_from_full_schedule(tmp_path, monkeypatch, interval):
    _build_watched_run(tmp_path, k_total=30, versions=(1, 2, 3))
    config = _eval_config(tmp_path, pairs_per_cell=24)
    writer = EpochMetricsWriter(tmp_path, "learner")
    for version in (1, 2, 3):
        if version == 2 and interval is None:
            continue  # A gap must not turn into an extra-long reporting budget.
        writer.append(
            {
                "kind": CHECKPOINT_PUBLISHED_KIND,
                "model_version": version,
                "timestamp": version * (interval or 533),
            }
        )
    # One second per game across the 11 sampled cells of this three-rung profile.
    monkeypatch.setattr(eval_run, "time", SimpleNamespace(perf_counter=iter((7.0, 29.0)).__next__))

    result = bench_candidate(tmp_path, config, FAST_PROFILE, GAME, n_pairs=1)

    assert result.games_played == 22
    assert result.games_per_checkpoint == 528
    assert result.feasible is (True if interval is not None else None)
    assert result.schedule_games == 21_024 - 30 * 3 * 48
    assert result.peak_checkpoint_version == 10
    assert result.peak_games_per_checkpoint == 576
    assert result.projected_peak_hours == pytest.approx(576 / 3600)
    if interval is None:
        assert result.peak_margin_seconds is None
    else:
        assert result.peak_margin_seconds == pytest.approx(interval - 576)
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    rendered = run_eval._render_bench(result)
    for field in (
        "schedule_games",
        "peak_checkpoint_version",
        "peak_games_per_checkpoint",
        "projected_peak_hours",
        "peak_margin_seconds",
    ):
        assert payload[field] == getattr(result, field)
        assert f"{field}: {payload[field]}" in rendered
    assert f"feasible: {result.feasible}" in rendered
    assert not (tmp_path / "eval").exists()


def test_bench_candidate_rejects_with_no_published_member_yet(tmp_path):
    run_dir = tmp_path / "run"
    _write_run_provenance(run_dir, checkpoint_count=1, eval_seed=1)
    checkpoint_dir(run_dir).mkdir(parents=True)  # no ckpt-*.pt inside
    config = _eval_config(run_dir)
    with pytest.raises(ValueError, match="no schedulable member checkpoint"):
        bench_candidate(run_dir, config, FAST_PROFILE, GAME, n_pairs=1)


def test_bench_candidate_rejects_non_positive_n_pairs(tmp_path):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=1)
    config = _eval_config(run_dir)
    with pytest.raises(ValueError, match="n_pairs"):
        bench_candidate(run_dir, config, FAST_PROFILE, GAME, n_pairs=0)


@pytest.mark.parametrize("closed", [False, True])
def test_publish_cadence_hours_uses_real_wall_clock_markers(tmp_path, closed):
    writer = EpochMetricsWriter(tmp_path, "learner")
    writer.append({"kind": "segment_start", "timestamp": 0, "is_cuda": True, "device": "cuda"})
    for version, hours in [(0, 0), (1, 2), (2, 5), (3, 9), (99, 99)]:
        writer.append(
            {"kind": CHECKPOINT_PUBLISHED_KIND, "model_version": version, "timestamp": hours * 3600}
        )
    if closed:
        writer.append({"kind": "segment_end", "timestamp": 100 * 3600})
    assert eval_run._publish_cadence_hours(tmp_path, 3) == pytest.approx(3.5)
    assert eval_run._publish_cadence_hours(tmp_path, 2) == pytest.approx(3)
    assert eval_run._publish_cadence_hours(tmp_path, 1) is None


@pytest.mark.parametrize("timestamps", [(0, 0), (2, 1)])
def test_publish_cadence_nonpositive_is_undefined(tmp_path, timestamps):
    writer = EpochMetricsWriter(tmp_path, "learner")
    for version, timestamp in enumerate(timestamps, 1):
        writer.append(
            {"kind": CHECKPOINT_PUBLISHED_KIND, "model_version": version, "timestamp": timestamp}
        )
    assert eval_run._publish_cadence_hours(tmp_path, 2) is None


def test_render_bench_includes_every_documented_field(tmp_path):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=1)
    config = _eval_config(run_dir)
    result = bench_candidate(run_dir, config, FAST_PROFILE, GAME, n_pairs=1)

    rendered = run_eval._render_bench(result)
    assert f"pair_records_sha256: {result.pair_records_sha256}" in rendered

    for token in (
        "candidate_version",
        "device",
        "eval_sims",
        "cells_benched",
        "games_played",
        "seconds_per_game",
        "games_per_hour",
        "projected per checkpoint",
        "publish_cadence_hours",
        "feasible",
    ):
        assert token in rendered


# --- scripts/run_eval.py: --report / --plateau, against a hand-built store --------


def test_cmd_report_shows_null_delta_before_the_k_set_completes(tmp_path):
    run_dir = tmp_path / "run"
    _hand_built_store(run_dir, checkpoint_count=2, scored_versions=[1])
    config = _make_config(str(run_dir))
    cfg_path = _write_eval_config_file(tmp_path / "eval_cfg.json", config)

    payload = run_eval.cmd_report(cfg_path)

    assert payload["verdict"]["checkpoints_evaluated"] == 1
    assert payload["verdict"]["k_target"] == 2
    assert payload["verdict"]["delta"] is None
    assert payload["verdict"]["authoritative"] is False
    assert "delta: null" in run_eval._render_report(payload)


def test_cmd_report_shows_delta_and_the_authoritative_distinction_once_complete(tmp_path):
    run_dir = tmp_path / "run"
    _hand_built_store(run_dir, checkpoint_count=1, scored_versions=[1])
    config = _make_config(str(run_dir), bootstrap_b=39)
    cfg_path = _write_eval_config_file(tmp_path / "eval_cfg.json", config)

    payload = run_eval.cmd_report(cfg_path)

    assert payload["eval_lag"] == 0
    assert payload["verdict"]["checkpoints_evaluated"] == 1 == payload["verdict"]["k_target"]
    assert payload["verdict"]["delta"] is not None
    assert payload["verdict"]["authoritative"] is False  # B=39, not the pinned production B
    rendered = run_eval._render_report(payload)
    assert "eval_lag: 0" in rendered
    assert "authoritative: False" in rendered


def test_report_and_plateau_bootstrap_seed_derives_from_the_harness_eval_seed(
    tmp_path, monkeypatch
):
    from core.eval_stats import bootstrap_seed

    run_dir = tmp_path / "run"
    # Watched run's own (unrelated M2.5) eval_seed=999; harness eval_seed=123.
    _hand_built_store(run_dir, checkpoint_count=1, scored_versions=[1], eval_seed=999)
    config = _make_config(str(run_dir), eval_seed=123)
    cfg_path = _write_eval_config_file(tmp_path / "eval_cfg.json", config)

    payload = run_eval.cmd_report(cfg_path)
    assert payload["verdict"]["bootstrap_seed"] == bootstrap_seed(123)
    assert payload["verdict"]["bootstrap_seed"] != bootstrap_seed(999)
    assert eval_run.report_is_current(run_dir, B=39, eval_seed=123)
    # A verdict seeded from any other eval seed is stale, never reused.
    assert not eval_run.report_is_current(run_dir, B=39, eval_seed=999)

    seen = {}

    def capture(run_dir_arg, **kwargs):
        seen.update(kwargs)
        return "sentinel"

    monkeypatch.setattr(run_eval, "detect_plateau", capture)
    assert run_eval.cmd_plateau(cfg_path) == "sentinel"
    assert seen == {"B": 39, "eval_seed": 123}


@pytest.mark.parametrize(("forms", "authoritative"), [((7,), False), ((5, 6, 7), True)])
def test_reduced_form_schedule_never_yields_an_authoritative_verdict(
    tmp_path, forms, authoritative
):
    run_dir = tmp_path / "run"
    _write_run_provenance(run_dir, checkpoint_count=1, eval_seed=999)
    # Production pair count / S on the cell, production B on the report.
    _write_scored_member(run_dir, 1, [1.0, 0.5] * (eval_protocol.PAIRS_PER_CELL // 2))
    _write_checkpoint_markers(run_dir, [1])
    config = _make_config(
        str(run_dir),
        forms=forms,
        pairs_per_cell=eval_protocol.PAIRS_PER_CELL,
        eval_sims=eval_protocol.EVAL_SIMS,
        rung8_lag_divisor=eval_protocol.RUNG8_LAG_DIVISOR,
        rung8_earliest_version=eval_protocol.RUNG8_EARLIEST_VERSION,
        bootstrap_b=eval_protocol.BOOTSTRAP_B_PRODUCTION,
    )
    assert config.production_schedule is authoritative
    cfg_path = _write_eval_config_file(tmp_path / "eval_cfg.json", config)

    verdict = run_eval.cmd_report(cfg_path)["verdict"]
    assert verdict["delta"] is not None  # complete K-set: Delta/CI/gate still reported
    assert verdict["authoritative"] is authoritative
    assert (verdict["reason"] is None) is authoritative
    # A stale authoritative verdict is never "current" for a reduced schedule.
    assert eval_run.report_is_current(
        run_dir,
        B=config.bootstrap_b,
        eval_seed=config.eval_seed,
        production_schedule=config.production_schedule,
    )
    assert eval_run.report_is_current(run_dir, B=config.bootstrap_b, production_schedule=False) is (
        not authoritative
    )


def test_public_build_verdict_derives_eligibility_and_seed_from_eval_provenance(tmp_path):
    """The public API, called without the CLI's arguments, must honor ``eval/config.json``."""
    from core import eval_stats

    run_dir = tmp_path / "run"
    _write_run_provenance(run_dir, checkpoint_count=1, eval_seed=999)
    _write_scored_member(run_dir, 1, [1.0, 0.5] * (eval_protocol.PAIRS_PER_CELL // 2))
    _write_checkpoint_markers(run_dir, [1])
    config = _make_config(
        str(run_dir),
        forms=(7,),
        eval_seed=123,
        pairs_per_cell=eval_protocol.PAIRS_PER_CELL,
        eval_sims=eval_protocol.EVAL_SIMS,
        rung8_lag_divisor=eval_protocol.RUNG8_LAG_DIVISOR,
        rung8_earliest_version=eval_protocol.RUNG8_EARLIEST_VERSION,
        bootstrap_b=eval_protocol.BOOTSTRAP_B_PRODUCTION,
    )
    assert not config.production_schedule
    eval_run.resolve_eval_launch(run_dir, config)

    verdict = eval_stats.build_verdict(run_dir, B=eval_protocol.BOOTSTRAP_B_PRODUCTION)
    assert verdict["delta"] is not None
    assert verdict["authoritative"] is False
    assert verdict["reason"] is not None
    assert verdict["bootstrap_seed"] == eval_stats.bootstrap_seed(123)

    # Explicit overrides that contradict the recorded provenance are refused.
    with pytest.raises(ValueError, match="production_schedule"):
        eval_stats.build_verdict(
            run_dir, B=eval_protocol.BOOTSTRAP_B_PRODUCTION, production_schedule=True
        )
    with pytest.raises(ValueError, match="eval_seed"):
        eval_stats.build_verdict(run_dir, B=eval_protocol.BOOTSTRAP_B_PRODUCTION, eval_seed=999)
    with pytest.raises(ValueError, match="eval_seed"):
        eval_stats.detect_plateau(run_dir, B=eval_protocol.BOOTSTRAP_B_PRODUCTION, eval_seed=999)
    # Matching explicit values are accepted.
    assert (
        eval_stats.build_verdict(
            run_dir,
            B=eval_protocol.BOOTSTRAP_B_PRODUCTION,
            eval_seed=123,
            production_schedule=False,
        )
        == verdict
    )


def test_cmd_plateau_smoke_reports_insufficient_data_tri_state_rendered_not_coerced(tmp_path):
    run_dir = tmp_path / "run"
    _hand_built_store(run_dir, checkpoint_count=1, scored_versions=[1])
    config = _make_config(str(run_dir))
    cfg_path = _write_eval_config_file(tmp_path / "eval_cfg.json", config)

    result = run_eval.cmd_plateau(cfg_path)

    assert isinstance(result, PlateauResult)
    assert result.outcome == PLATEAU_OUTCOME_INSUFFICIENT_DATA

    rendered = run_eval._render_plateau(result)
    # The tri-state is rendered as its own literal name -- never coerced to a
    # True/False-shaped string anywhere on its own line.
    assert rendered.splitlines()[0] == f"outcome: {PLATEAU_OUTCOME_INSUFFICIENT_DATA}"
    assert "True" not in rendered.splitlines()[0]
    assert "False" not in rendered.splitlines()[0]


# --- partial-cell report golden (P2.2): never opens a mid-write cell --------------


def test_report_with_a_cell_mid_write_never_opens_it_and_matches_last_complete_prefix(tmp_path):
    """A report generated while a later member's cell is mid-write must never
    open that cell's file, and must byte-equal the report generated from the
    last complete prefix.

    Registering member 2's required cell set and partially writing (header +
    one of its two declared pairs, never ``complete_cell``-ed) into exactly
    one of its cells changes nothing ``load_snapshot`` can see: a "scheduled"
    (not "complete") cell contributes to neither ``completed_cell_ids`` nor
    the fit, so the second report is computed from *exactly* the same
    evidence as the first -- and if ``load_snapshot`` had tried to open the
    partial file for its post-hoc pair-count cross-check (the check completed
    cells alone are subject to), it would raise ``ManifestError`` (the file
    has only 1 of its declared 2 pairs); the absence of that error is itself
    proof the partial file was never opened.
    """
    run_dir = tmp_path / "run"
    _hand_built_store(run_dir, checkpoint_count=2, scored_versions=[1])
    b = 39
    # The harness's own eval seed backs the bootstrap (§9 pin 7), so the
    # direct calls pass it exactly as the script's --report does.
    config = _make_config(str(run_dir), bootstrap_b=b)
    seed = config.eval_seed

    report_before = build_verdict(run_dir, B=b, eval_seed=seed)
    verdict_bytes_before = verdict_path(run_dir).read_bytes()
    elo_curve_bytes_before = elo_curve_path(run_dir).read_bytes()

    header2 = _lag_header(candidate_version=2, rung=7, opponent_id="random", n_pairs=2)
    register_member(run_dir, 2, [header2.cell_id.to_string()])
    path2 = cell_path(run_dir, header2.cell_id.to_string())
    next_index = open_cell_for_write(run_dir, header2)
    append_pair_record(
        path2,
        PairRecord(
            pair_index=next_index,
            pair_seed=derive_seed(header2.cell_seed, "pair", next_index),
            score_a=1.0,
            games=(
                GameRecordSnapshot(plies=1, opening=0),
                GameRecordSnapshot(plies=1, opening=0),
            ),
        ),
    )
    # Deliberately never complete_cell()'d: this cell stays "scheduled" --
    # a real, on-disk, mid-write cell -- for the rest of this test.

    report_after = build_verdict(run_dir, B=b, eval_seed=seed)

    assert report_after == report_before
    assert verdict_path(run_dir).read_bytes() == verdict_bytes_before
    assert elo_curve_path(run_dir).read_bytes() == elo_curve_bytes_before

    # And via the script's own --report entrypoint too.
    cfg_path = _write_eval_config_file(tmp_path / "eval_cfg.json", config)
    payload = run_eval.cmd_report(cfg_path)
    assert payload["verdict"] == report_after == report_before


def test_rung8_config_values_select_the_stamped_opponents():
    cells = required_cell_ids(10, FAST_PROFILE, range(1, 11), 32, (7,), lag_divisor=2, earliest=2)
    historical = {
        parse_cell_id(cid).opponent_id
        for cid in cells
        if parse_cell_id(cid).opponent_id.startswith("rung7-v1-")
    }
    assert historical == {agent_identity(7, 2), agent_identity(7, 9)}


def test_eval_profile_rejects_duplicate_agent_names():
    with pytest.raises(ValueError, match="unique"):
        EvalProfile({1: RandomAgent, 2: RandomAgent})


def test_interruption_inside_game_preserves_finished_pairs(tmp_path, monkeypatch):
    import core.runner as runner

    baseline = tmp_path / "baseline"
    killed = tmp_path / "killed"
    for directory in (baseline, killed):
        _build_watched_run(directory, k_total=1)
    config = _eval_config(baseline, pairs_per_cell=4, forms=(7,))
    run_watch_loop(baseline, config, FAST_PROFILE, GAME, single_pass=True)
    real_play = runner.play_game
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 7:
            raise KeyboardInterrupt()
        return real_play(*args, **kwargs)

    monkeypatch.setattr(runner, "play_game", interrupt)
    config = dataclasses.replace(config, run_dir=str(killed))
    with pytest.raises(KeyboardInterrupt):
        run_watch_loop(killed, config, FAST_PROFILE, GAME, single_pass=True)
    paths = sorted(cells_dir(killed).glob("*.jsonl"))
    assert len(paths) == 1
    assert len(read_cell(paths[0])[1]) == 3
    monkeypatch.setattr(runner, "play_game", real_play)
    run_watch_loop(killed, config, FAST_PROFILE, GAME, single_pass=True)
    assert _cell_bytes(killed) == _cell_bytes(baseline)


def test_failed_report_hook_does_not_stop_scoring_and_relaunch_retries(tmp_path):
    _build_watched_run(tmp_path, k_total=2)
    calls = []

    def fail(version):
        calls.append(version)
        raise ValueError("missing metrics")

    config = _eval_config(tmp_path, forms=(7,))
    result = run_watch_loop(
        tmp_path, config, FAST_PROFILE, GAME, single_pass=True, on_member_complete=fail
    )
    assert result.completed_members == (1, 2)
    assert calls == [1, 2]
    calls.clear()
    run_watch_loop(
        tmp_path, config, FAST_PROFILE, GAME, single_pass=True, on_member_complete=calls.append
    )
    assert calls == [2]  # retried, coalesced to the newest complete member


@pytest.mark.parametrize("mode", ["--report", "--plateau"])
def test_report_modes_refuse_drift_before_writing(tmp_path, mode):
    _hand_built_store(tmp_path, checkpoint_count=1, scored_versions=[1])
    original = _make_config(str(tmp_path))
    eval_run.write_eval_provenance(tmp_path, original)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    config_path = _write_eval_config_file(
        tmp_path / "changed.json", dataclasses.replace(original, bootstrap_b=79)
    )
    with pytest.raises(EvalRelaunchRefusedError, match="bootstrap_b"):
        (run_eval.cmd_report if mode == "--report" else run_eval.cmd_plateau)(config_path)
    assert all(p.read_bytes() == content for p, content in before.items())
    assert run_eval.main([str(config_path), mode]) == 1


@pytest.mark.parametrize(
    "flags",
    [
        ["--poll-interval", "-1"],
        ["--poll-interval", "nan"],
        ["--poll-interval", "inf"],
        ["--max-idle-polls", "0"],
        ["--bench", "--bench-pairs", "0"],
        ["--report", "--single-pass"],
        ["--plateau", "--poll-interval", "1"],
        ["--bench-pairs", "1"],
    ],
)
def test_cli_rejects_invalid_or_irrelevant_flags(flags):
    with pytest.raises(SystemExit) as exc:
        run_eval.main(["unused.json", *flags])
    assert exc.value.code == 2


def test_invalid_training_directory_creates_no_eval_artifacts(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_watch_loop(tmp_path, _eval_config(tmp_path), FAST_PROFILE, GAME, single_pass=True)
    assert not (tmp_path / "eval").exists()


def test_liveness_constants_golden():
    assert (
        eval_protocol.LIVENESS_MAX_LAG,
        eval_protocol.LIVENESS_BREACH_CONSECUTIVE,
        eval_protocol.LIVENESS_MAX_THROUGHPUT_DEGRADATION,
        eval_protocol.LIVENESS_OBSERVATION_RULE_VERSION,
    ) == (4, 2, 0.05, 9)
    assert eval_run.LIVENESS_OBSERVATION_RULE["version"] == 9
    assert "learner" in eval_run.LIVENESS_OBSERVATION_RULE["lag"]
    assert "execution.json" in eval_run.LIVENESS_OBSERVATION_RULE["throughput"]
    assert "CPU" in eval_run.LIVENESS_OBSERVATION_RULE["throughput"]
    assert "pairs per worker" in eval_run.LIVENESS_OBSERVATION_RULE["throughput"]
    assert set(eval_run.LIVENESS_OBSERVATION_RULE) == {
        "version",
        "lag",
        "throughput",
        "in_run_series",
    }
    # Operational, never fingerprinted (pin 10's stated exception).
    assert not any(key.startswith("LIVENESS") for key in eval_protocol.REGISTRY)


def test_liveness_samples_publishes_while_play_is_blocked(tmp_path, monkeypatch):
    _build_watched_run(tmp_path, k_total=6, versions=[])
    (tmp_path / "eval").mkdir()
    with eval_run._monitor_liveness(tmp_path, 6, 0.01) as monitor:
        for version in range(1, 7):
            (checkpoint_dir(tmp_path) / f"ckpt-{version}.pt").parent.mkdir(exist_ok=True)
            (checkpoint_dir(tmp_path) / f"ckpt-{version}.pt").touch()
        import time

        deadline = time.monotonic() + 3
        while len(monitor.samples) < 6 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert [sample["lag"] for sample in monitor.samples] == list(range(1, 7))
    report = json.loads((tmp_path / "eval" / "liveness.json").read_text())
    assert report["lag_breached"] is True
    assert report["final_post_training_lag"] == 6
    assert report["constants"] == {
        "max_lag": 4,
        "breach_consecutive": 2,
        "max_throughput_degradation": 0.05,
        "throughput_counts": {"warmup_games": 50, "measure_games": 200},
    }


def test_two_processes_cannot_write_same_store(tmp_path):
    import subprocess

    _build_watched_run(tmp_path, k_total=1)
    config = _eval_config(tmp_path)
    # A separate interpreter holds the OS lock, avoiding inherited descriptors.
    code = (
        "import fcntl, pathlib, sys; p=pathlib.Path(sys.argv[1]); "
        "p.parent.mkdir(exist_ok=True); f=p.open('a+'); "
        "fcntl.flock(f, fcntl.LOCK_EX); print('locked', flush=True); sys.stdin.read()"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path / "eval" / ".writer.lock")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout.readline().strip() == "locked"
        with pytest.raises(ValueError, match="writer already running"):
            run_watch_loop(tmp_path, config, FAST_PROFILE, GAME, single_pass=True)
        assert not eval_run.eval_config_path(tmp_path).exists()
    finally:
        process.communicate(timeout=5)
    result = run_watch_loop(tmp_path, config, FAST_PROFILE, GAME, single_pass=True)
    assert result.completed_members == (1,)
    assert (
        json.loads((tmp_path / "eval" / "liveness.json").read_text())["final_post_training_lag"]
        == 0
    )


def test_liveness_recovers_publish_time_lag_after_downtime(tmp_path):
    import time

    _build_watched_run(tmp_path, k_total=1)
    published_at = time.time() - 60
    writer = EpochMetricsWriter(tmp_path, "learner")
    writer.append(
        {"kind": CHECKPOINT_PUBLISHED_KIND, "model_version": 1, "timestamp": published_at}
    )
    _write_scored_member(tmp_path, 1, [1.0])
    with eval_run._monitor_liveness(tmp_path, 1, 0.01) as monitor:
        assert monitor.samples[0]["lag"] == 1
        assert monitor.samples[0]["timestamp"] == published_at
        assert monitor.samples[0]["source"] == "publish_marker"
    report = json.loads((tmp_path / "eval" / "liveness.json").read_text())
    assert report["final_post_training_lag"] == 0
    assert report["caught_up"] is True


#: The counts ``_throughput_windows`` measures by default (unit tests pass them).
_UNIT_COUNTS = {"warmup_games": 5, "measure_games": 10}


def _throughput_windows(on_duration=100, *, warmup_games=5, measure_games=10):
    common = {
        "restored_checkpoint": "sha256:optimizer-replay",
        "config_identity": "sha256:config",
        "hardware_identity": "one-gpu-A100",
        "seeds": {"run": 9},
        "start_monotonic": 1000.0,
        "start_completed_games": warmup_games,
        "end_completed_games": warmup_games + measure_games,
        "start_learner_steps": 100,
        "end_learner_steps": 200,
    }
    return {
        "warmup_games": warmup_games,
        "measure_games": measure_games,
        "harness_off": {**common, "end_monotonic": 1100.0, "eval_active": False},
        "harness_on": {
            **common,
            "start_monotonic": 1200.0,
            "end_monotonic": 1200.0 + on_duration,
            "eval_active": True,
            "eval_sims": 512,
            "eval_device": "cpu",
            "eval_workers": 1,
            "eval_torch_threads": 6,
            "eval_checkpoint": "sha256:fixed-eval",
        },
    }


def _watched_windows(run_dir, duration=100):
    raw, launch = read_stored_config_document(run_dir)
    counts = launch.run.throughput
    windows = _throughput_windows(
        duration, warmup_games=counts.warmup_games, measure_games=counts.measure_games
    )
    for arm in ("harness_off", "harness_on"):
        windows[arm]["config_identity"] = compute_document_hash(raw)
    return windows


@pytest.mark.parametrize(
    "change",
    [
        {"start_monotonic": 1099.0},
        {"start_monotonic": 800.0, "end_monotonic": 900.0},
        {"start_completed_games": 6, "end_completed_games": 16},
        {"eval_call_start": 1150.0},
        {"eval_call_start": 1150.0, "eval_call_end": 1350.0, "eval_elapsed": 149.0},
        {"eval_call_start": 1150.0, "eval_call_end": 1350.0, "eval_elapsed": 201.0},
        {"eval_call_start": 1150.0, "eval_call_end": 1350.0, "eval_elapsed": float("nan")},
        {"eval_games": 0},
        {"eval_games": 25},
        {"eval_sims": 512.0},
    ],
)
def test_liveness_rejects_contradictory_windows(change):
    windows = _throughput_windows()
    windows["harness_on"].update(change)
    with pytest.raises(ValueError):
        eval_run.compare_liveness_throughput(
            windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS
        )


def _add_observations(windows):
    # Wall clocks need not advance at the monotonic clock's rate.
    for side, start in (("harness_off", 12), ("harness_on", 120)):
        windows[side].update(
            start_actor_timestamp=start,
            end_actor_timestamp=start + 97,
            start_detection_seconds=0,
            end_detection_seconds=0.0999,
            seeds={"run_seed": 1, "eval_seed": 0},
        )
    windows["harness_on"].update(
        eval_checkpoint={"member": 2, "sha256": "h2", "members": {"1": "h1", "2": "h2"}},
        eval_games=26,
    )
    return windows


@pytest.mark.parametrize("side", ["harness_off", "harness_on"])
@pytest.mark.parametrize(
    "change",
    [
        {"start_actor_timestamp": float("inf")},
        {"end_actor_timestamp": 1},
        {"end_detection_seconds": 0.1},
        {"start_detection_seconds": -0.001},
        {"start_detection_seconds": False},
        {"end_detection_seconds": float("nan")},
        {"seeds": {"run_seed": True, "eval_seed": 0}},
        {"seeds": {"run_seed": 1, "eval_seed": 0.0}},
    ],
)
def test_liveness_checks_observer_boundaries_and_seeds_on_both_arms(side, change):
    windows = _add_observations(_throughput_windows())
    windows[side].update(change)
    with pytest.raises(ValueError):
        eval_run.compare_liveness_throughput(
            windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS
        )


@pytest.mark.parametrize(
    "checkpoint",
    [
        {"member": 0, "sha256": "init"},
        {"member": True, "sha256": "h1"},
        {"member": 2, "sha256": "h2", "members": {"1": "h1"}},
        {"member": 2, "sha256": "h1", "members": {"1": "h1", "2": "h2"}},
        {"member": 2, "members": {"2": None}},
        {"members": {"2": "h2"}},
    ],
)
def test_liveness_rejects_an_inconsistent_reference_member(checkpoint):
    windows = _add_observations(_throughput_windows())
    windows["harness_on"]["eval_checkpoint"] = checkpoint
    with pytest.raises(ValueError, match="eval_checkpoint"):
        eval_run.compare_liveness_throughput(
            windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS
        )


def test_incomplete_observations_never_replace_a_valid_trial_or_block_lag(tmp_path):
    _build_watched_run(tmp_path, k_total=1)
    windows = _add_observations(_watched_windows(tmp_path))
    path = tmp_path / "eval" / "liveness-throughput.json"
    report = eval_run.build_liveness_report(tmp_path, throughput_windows=windows, eval_device="cpu")
    assert report["throughput_breached"] is False
    assert report["throughput_degradation"] == 0.0
    saved = path.read_bytes()

    del windows["harness_off"]["end_detection_seconds"]
    with pytest.raises(ValueError, match="end_detection_seconds"):
        eval_run.build_liveness_report(tmp_path, throughput_windows=windows, eval_device="cpu")
    assert path.read_bytes() == saved

    path.write_text(json.dumps(windows))
    report = eval_run.build_liveness_report(tmp_path, eval_device="cpu")
    assert report["throughput_breached"] is None
    assert "end_detection_seconds" in report["throughput_reason"]
    assert json.loads(path.read_text()) == windows


@pytest.mark.parametrize(
    "invalid",
    [
        "null",
        "[]",
        '{"workers":4,"workers":1,"device":"cpu","torch_threads":6}',
    ],
)
def test_invalid_launch_record_cannot_qualify_a_saved_trial(tmp_path, invalid):
    _build_watched_run(tmp_path, k_total=1)
    windows = _watched_windows(tmp_path)
    # Before any launch the standalone baseline can be recorded.
    assert eval_run.read_eval_execution(tmp_path) is None
    eval_run.build_liveness_report(tmp_path, throughput_windows=windows, eval_device="cpu")
    saved_path = tmp_path / "eval" / "liveness-throughput.json"
    before = saved_path.read_bytes()
    eval_run.write_eval_execution(tmp_path, device="cpu", workers=4, torch_threads=1)
    mismatch = eval_run.build_liveness_report(tmp_path, eval_device="cpu")
    assert mismatch["throughput_breached"] is None

    path = eval_run.eval_execution_path(tmp_path)
    path.write_text(invalid)
    report = eval_run.build_liveness_report(tmp_path, eval_device="cpu")
    assert report["throughput_breached"] is None
    assert report["throughput_degradation"] is None
    assert "execution" in report["throughput_reason"]
    assert report["lag_samples"] == mismatch["lag_samples"]
    with pytest.raises(ValueError, match="execution"):
        eval_run.build_liveness_report(
            tmp_path, throughput_windows=_watched_windows(tmp_path, duration=101), eval_device="cpu"
        )
    assert saved_path.read_bytes() == before
    assert path.read_text() == invalid


@pytest.mark.parametrize("arm", ["harness_off", "harness_on"])
@pytest.mark.parametrize(
    ("field", "key", "wrong"),
    [
        ("restored_checkpoint", "restored_games", 0.0),
        ("restored_checkpoint", "restored_steps", True),
        ("hardware_identity", "is_cuda", 1),
        ("hardware_identity", "gpu_memory_bytes", 1024.0),
    ],
)
def test_liveness_checks_each_arms_recorded_types(arm, field, key, wrong):
    windows = _throughput_windows()
    for side in ("harness_off", "harness_on"):
        windows[side].update(
            restored_checkpoint={"restored_games": 0, "restored_steps": 1},
            hardware_identity={"is_cuda": True, "gpu_memory_bytes": 1024},
        )
    windows[arm][field][key] = wrong
    with pytest.raises(ValueError, match=key):
        eval_run.compare_liveness_throughput(
            windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS
        )


@pytest.mark.parametrize("key", ["restored_checkpoint", "hardware_identity", "config_identity"])
def test_liveness_cannot_match_a_boolean_identity_to_a_number(key):
    windows = _throughput_windows()
    windows["harness_off"][key] = 1
    windows["harness_on"][key] = True
    with pytest.raises(ValueError, match=key):
        eval_run.compare_liveness_throughput(
            windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS
        )


def test_unreadable_launch_does_not_interrupt_lag_or_qualify_a_trial(tmp_path):
    _build_watched_run(tmp_path, k_total=1)
    windows = _watched_windows(tmp_path)
    before = eval_run.build_liveness_report(tmp_path, throughput_windows=windows, eval_device="cpu")
    path = eval_run.eval_execution_path(tmp_path)
    path.mkdir()
    report = eval_run.build_liveness_report(tmp_path, eval_device="cpu")
    assert report["throughput_breached"] is None
    assert "cannot read execution.json" in report["throughput_reason"]
    assert report["lag_samples"] == before["lag_samples"]
    assert path.is_dir()


def test_lost_execution_cannot_restore_a_pass_after_a_real_launch(tmp_path):
    _build_watched_run(tmp_path, k_total=1)
    windows = _watched_windows(tmp_path)
    windows["harness_on"]["eval_workers"] = 4
    before = eval_run.build_liveness_report(tmp_path, throughput_windows=windows, eval_device="cpu")
    assert before["throughput_breached"] is False

    result = run_watch_loop(tmp_path, _eval_config(tmp_path), FAST_PROFILE, GAME, single_pass=True)
    assert result.completed_members == (1,)
    assert eval_run.read_eval_execution(tmp_path)["workers"] == 1
    report = eval_run.build_liveness_report(tmp_path, eval_device="cpu")
    assert report["throughput_breached"] is None

    path = eval_run.eval_execution_path(tmp_path)
    path.rename(tmp_path / "held.json")
    missing = eval_run.build_liveness_report(tmp_path, eval_device="cpu")
    assert missing["throughput_breached"] is None
    assert "execution.json" in missing["throughput_reason"]
    assert missing["current_lag"] == 0
    assert not path.exists()
    with pytest.raises(ValueError, match="execution.json"):
        eval_run.build_liveness_report(tmp_path, throughput_windows=windows, eval_device="cpu")

    (tmp_path / "held.json").rename(path)
    restored = eval_run.build_liveness_report(tmp_path, eval_device="cpu")
    assert restored["throughput_reason"] == report["throughput_reason"]


def test_liveness_checks_the_restore_and_conservative_play_interval():
    windows = _throughput_windows()
    restore = {"restored_games": 16, "restored_steps": 100}
    for side in ("harness_off", "harness_on"):
        arm = windows[side]
        arm.update(restored_checkpoint=restore, start_completed_games=21, end_completed_games=31)
    windows["harness_on"].update(eval_call_start=1150, eval_call_end=1350, eval_elapsed=150)

    def compare():
        return eval_run.compare_liveness_throughput(
            windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS
        )

    assert compare()["throughput_breached"] is False
    restore["restored_games"] = 15
    with pytest.raises(ValueError, match="restored_games"):
        compare()
    restore.update(restored_games=16, restored_steps=101)
    with pytest.raises(ValueError, match="restored_steps"):
        compare()


def test_liveness_rejects_nonfinite_derived_rates():
    windows = _throughput_windows()
    windows["harness_off"].update(start_monotonic=0, end_monotonic=1e-307)
    with pytest.raises(ValueError, match="finite"):
        eval_run.compare_liveness_throughput(
            windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS
        )


@pytest.mark.parametrize(
    "execution",
    [
        {"workers": 1, "torch_threads": 6, "device": "cuda"},
        {"workers": True, "torch_threads": 6, "device": "cpu"},
        {"workers": 1, "torch_threads": 6},
    ],
)
def test_liveness_requires_a_matching_launch_record(execution):
    result = eval_run.compare_liveness_throughput(
        _throughput_windows(),
        eval_device="cpu",
        throughput_counts=_UNIT_COUNTS,
        eval_execution=execution,
    )
    assert result["throughput_breached"] is None
    assert result["throughput_reason"].startswith("insufficient_data")


def test_liveness_uses_the_original_training_digest_after_migration(tmp_path):
    _build_watched_run(tmp_path, k_total=1, versions=[])
    source = ROOT / "tests" / "fixtures" / "run_identity" / "config_v1.json"
    (tmp_path / "config.json").write_bytes(source.read_bytes())
    windows = _watched_windows(tmp_path)
    report = eval_run.build_liveness_report(tmp_path, throughput_windows=windows, eval_device="cpu")
    assert report["throughput_breached"] is False
    assert (tmp_path / "config.json").read_bytes() == source.read_bytes()


def test_liveness_rejects_upload_for_a_different_execution_without_overwriting(tmp_path):
    _build_watched_run(tmp_path, k_total=1)
    windows = _watched_windows(tmp_path)
    launch = eval_run.write_eval_execution(tmp_path, device="cpu", workers=1, torch_threads=6)
    if "cpu_ids" in launch:
        for arm in ("harness_off", "harness_on"):
            windows[arm]["training_cpu_ids"] = launch["cpu_ids"]
        windows["harness_on"]["eval_cpu_ids"] = launch["cpu_ids"]
    eval_run.build_liveness_report(tmp_path, throughput_windows=windows, eval_device="cpu")
    path = tmp_path / "eval" / "liveness-throughput.json"
    saved = path.read_bytes()
    windows["harness_on"]["eval_workers"] = 2
    with pytest.raises(ValueError, match="insufficient_data"):
        eval_run.build_liveness_report(tmp_path, throughput_windows=windows, eval_device="cpu")
    assert path.read_bytes() == saved


def test_liveness_validates_watched_config_before_replacing_evidence(tmp_path):
    _build_watched_run(tmp_path, k_total=1)
    evidence = tmp_path / "eval" / "liveness-throughput.json"
    windows = _watched_windows(tmp_path)
    for arm in ("harness_off", "harness_on"):
        windows[arm]["config_identity"] = "sha256:" + windows[arm]["config_identity"]
    eval_run.build_liveness_report(tmp_path, throughput_windows=windows, eval_device="cpu")
    saved = evidence.read_bytes()
    for arm in ("harness_off", "harness_on"):
        windows[arm]["config_identity"] = "0" * 64
    with pytest.raises(ValueError, match="config_identity"):
        eval_run.build_liveness_report(tmp_path, throughput_windows=windows, eval_device="cpu")
    assert evidence.read_bytes() == saved

    # A stale file from a prior launch must not stop lag monitoring or qualify this one.
    evidence.write_text(json.dumps(windows))
    report = eval_run.build_liveness_report(tmp_path, eval_device="cpu")
    assert report["throughput_breached"] is None
    assert "config_identity" in report["throughput_reason"]
    assert json.loads(evidence.read_text()) == windows


@pytest.mark.parametrize("duration, breached", [(100, False), (100 / 0.95, False), (120, True)])
def test_liveness_throughput_comparison_and_breach(duration, breached):
    report = eval_run.compare_liveness_throughput(
        _throughput_windows(duration), eval_device="cpu", throughput_counts=_UNIT_COUNTS
    )
    assert report["throughput_breached"] is breached
    assert report["throughput_degradation"] == pytest.approx(1 - 100 / duration)
    assert report["games_per_gpu_hour"]["harness_off"] == 360
    assert report["learner_steps_per_second"]["harness_on"] == pytest.approx(100 / duration)


@pytest.mark.parametrize(
    "field, value",
    [
        ("restored_checkpoint", "different"),
        ("eval_active", False),
        ("end_completed_games", 14),
        ("end_learner_steps", 100),
        ("eval_sims", 4),
        ("eval_device", "cuda"),
        ("end_monotonic", float("nan")),
    ],
)
def test_liveness_throughput_rejects_unmatched_or_invalid_evidence(field, value):
    windows = _throughput_windows()
    windows["harness_on"][field] = value
    with pytest.raises(ValueError):
        eval_run.compare_liveness_throughput(
            windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS
        )


@pytest.mark.parametrize("counts", [None, {"warmup_games": 50, "measure_games": 200}])
def test_liveness_throughput_requires_the_configured_counts(counts):
    with pytest.raises(ValueError):
        eval_run.compare_liveness_throughput(
            _throughput_windows(), eval_device="cpu", throughput_counts=counts
        )


def test_liveness_throughput_accepts_a_zero_configured_warmup():
    windows = _throughput_windows(warmup_games=0)
    counts = {"warmup_games": 0, "measure_games": 10}
    report = eval_run.compare_liveness_throughput(
        windows, eval_device="cpu", throughput_counts=counts
    )
    assert report["throughput_breached"] is False


def test_liveness_report_rejects_counts_off_the_watched_run_config(tmp_path):
    """Codex round 3: a 1/1 window must not pass against a stored 50/200 config."""
    _build_watched_run(tmp_path, k_total=1)
    stored = read_stored_config(tmp_path).run.throughput
    assert (stored.warmup_games, stored.measure_games) == (50, 200)
    windows = _throughput_windows(warmup_games=1, measure_games=1)
    with pytest.raises(ValueError, match="throughput.warmup_games=50"):
        eval_run.build_liveness_report(tmp_path, throughput_windows=windows, eval_device="cpu")
    assert not (tmp_path / "eval" / "liveness-throughput.json").exists()
    matched = _watched_windows(tmp_path)
    report = eval_run.build_liveness_report(tmp_path, throughput_windows=matched, eval_device="cpu")
    assert report["throughput_breached"] is False
    assert report["constants"]["throughput_counts"] == {"warmup_games": 50, "measure_games": 200}


def test_liveness_cli_records_and_reuses_counterfactual_evidence(tmp_path):
    _build_watched_run(tmp_path, k_total=1)
    config = _eval_config(tmp_path)
    config_path = _write_eval_config_file(tmp_path / "eval-input.json", config)
    windows_path = tmp_path / "windows.json"
    windows_path.write_text(json.dumps(_watched_windows(tmp_path, 120)))
    report = run_eval.cmd_liveness(config_path, windows_path)
    assert report["throughput_breached"] is True
    windows_path.write_text("null")
    with pytest.raises(ValueError, match="JSON object"):
        run_eval.cmd_liveness(config_path, windows_path)
    assert run_eval.cmd_liveness(config_path)["throughput_windows"] == report["throughput_windows"]
    assert eval_run.compare_liveness_throughput(None)["throughput_breached"] is None


def test_duplicate_window_fields_cannot_replace_or_certify_trial(tmp_path):
    _build_watched_run(tmp_path, k_total=1)
    config = _write_eval_config_file(tmp_path / "eval-input.json", _eval_config(tmp_path))
    windows = tmp_path / "windows.json"
    windows.write_text(json.dumps(_watched_windows(tmp_path, duration=120)))
    assert run_eval.cmd_liveness(config, windows)["throughput_breached"] is True
    saved = tmp_path / "eval" / "liveness-throughput.json"
    prior = saved.read_bytes()

    # A last-key-wins decoder would lose the 120-second ON window and pass.
    ambiguous = json.dumps(_watched_windows(tmp_path)).replace(
        '"end_monotonic": 1300.0', '"end_monotonic": 1320.0, "end_monotonic": 1300.0'
    )
    assert ambiguous.count('"end_monotonic"') == 3
    windows.write_text(ambiguous)
    with pytest.raises(ValueError, match="duplicate.*end_monotonic"):
        run_eval.cmd_liveness(config, windows)
    assert saved.read_bytes() == prior

    saved.write_text(ambiguous)
    report = run_eval.cmd_liveness(config)
    assert report["throughput_breached"] is None
    assert "end_monotonic" in report["throughput_reason"]
    assert saved.read_text() == ambiguous


def test_liveness_missing_publish_markers_cannot_pass_bound(tmp_path):
    _build_watched_run(tmp_path, k_total=1)
    EpochMetricsWriter(tmp_path, "learner").append({"kind": "segment_start", "timestamp": 0})
    report = run_eval.cmd_liveness(
        _write_eval_config_file(tmp_path / "eval.json", _eval_config(tmp_path))
    )
    assert report["lag_samples_complete"] is False
    assert report["lag_breached"] is None
    assert report["lag_bound_met"] is None


def test_checkpoint_observation_alone_cannot_certify_publish_time_bound(tmp_path):
    _build_watched_run(tmp_path, k_total=1)
    _write_scored_member(tmp_path, 1, [1.0])
    report = eval_run.build_liveness_report(tmp_path)
    assert report["caught_up"] is True
    assert report["lag_bound_met"] is None
    assert report["lag_samples_complete"] is False


@pytest.mark.parametrize("sims", [4, 64, 512])
def test_scheduling_identities_match_actual_candidate_and_historical_factories(tmp_path, sims):
    _build_watched_run(tmp_path, k_total=2)
    cache = _CandidateCache(checkpoint_dir(tmp_path), GAME, "cpu", sims)
    config = _eval_config(tmp_path, eval_sims=sims)
    cells = required_cell_ids(2, FAST_PROFILE, (1, 2), 2, config.forms, eval_sims=sims)
    rungs = {
        FAST_PROFILE.rung_identity(rung): factory
        for rung, factory in FAST_PROFILE.network_free_rungs.items()
    }
    for cid in cells:
        parsed = parse_cell_id(cid)
        assert cache.candidate_factory(2, parsed.rung)(0).name == parsed.candidate_identity
        assert (
            _resolve_opponent_factory(parsed.opponent_id, rungs, cache)(0).name
            == parsed.opponent_id
        )
        assert ("-s" in parsed.candidate_identity) is (sims != 512 and parsed.rung in (6, 7))


def test_historical_factory_refuses_identity_for_a_different_budget(tmp_path):
    _build_watched_run(tmp_path, k_total=1)
    cache = _CandidateCache(checkpoint_dir(tmp_path), GAME, "cpu", 4)
    with pytest.raises(ValueError, match="budget"):
        _resolve_opponent_factory(agent_identity(7, 1, eval_sims=64), {}, cache)


def test_search_config_rejects_a_single_simulation_before_launch():
    with pytest.raises(ValueError, match="integer >= 2"):
        _make_config("unused", eval_sims=1)
    # Form 7 is mandatory, so a search budget is validated for every config.
    with pytest.raises(ValueError, match="integer >= 2"):
        _make_config("unused", eval_sims=1, forms=(7,))


def test_liveness_on_arm_device_is_the_configured_device_not_a_literal():
    windows = _throughput_windows()
    windows["harness_on"]["eval_device"] = "cuda"
    assert (
        eval_run.compare_liveness_throughput(
            windows, eval_device="cuda", throughput_counts=_UNIT_COUNTS
        )["throughput_breached"]
        is False
    )
    with pytest.raises(ValueError, match="configured eval device"):
        eval_run.compare_liveness_throughput(
            windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS
        )
    with pytest.raises(ValueError, match="configured eval device"):
        eval_run.compare_liveness_throughput(windows, throughput_counts=_UNIT_COUNTS)


def test_liveness_report_stamps_observation_rule_and_interval_series(tmp_path):
    _build_watched_run(tmp_path, k_total=2)
    actor = EpochMetricsWriter(tmp_path, "actor0")
    learner = EpochMetricsWriter(tmp_path, "learner")
    learner.append(
        {
            "kind": CHECKPOINT_PUBLISHED_KIND,
            "model_version": 1,
            "learner_step": 10,
            "timestamp": 100.0,
        }
    )
    # The production actor's per-game flush: one grouped line per game (the
    # learner's markers stay single-record lines).
    for timestamp in (150.0, 200.0, 250.0):
        actor.append_many(
            [
                {"kind": "delta", "series": "games_completed", "value": 2, "timestamp": timestamp},
                {
                    "kind": "delta",
                    "series": "inference_batches",
                    "value": 7,
                    "timestamp": timestamp,
                },
            ]
        )
    learner.append(
        {
            "kind": CHECKPOINT_PUBLISHED_KIND,
            "model_version": 2,
            "learner_step": 40,
            "timestamp": 400.0,
        }
    )
    report = eval_run.build_liveness_report(tmp_path)
    assert report["observation_rule"] == eval_run.LIVENESS_OBSERVATION_RULE
    assert [s["published_version"] for s in report["lag_samples"]] == [1, 2]
    (row,) = report["interval_throughput"]
    assert (row["from_version"], row["to_version"], row["interval_seconds"]) == (1, 2, 300.0)
    assert row["games_per_hour"] == pytest.approx(3600 * 6 / 300)
    assert row["learner_steps_per_sec"] == pytest.approx(30 / 300)


@pytest.mark.parametrize("parallel", [False, True])
def test_live_lag_refreshes_during_the_report_after_the_last_publish(tmp_path, parallel):
    """Scoring can occupy the writer for minutes while a reader watches catch-up."""
    import time

    _build_watched_run(tmp_path, k_total=2)
    path = tmp_path / "eval" / "liveness.json"
    samples = path.with_suffix(".jsonl")
    seen = []

    def read_while_busy(version):
        before = samples.read_bytes()
        deadline = time.monotonic() + 5
        while True:
            status = json.loads(path.read_bytes())
            if status["current_lag"] == 2 - version or time.monotonic() >= deadline:
                break
            time.sleep(0.01)
        seen.append((version, status, before, samples.read_bytes()))

    execution = eval_run.EvalExecution(workers=2, torch_threads=1, pairs_per_worker=2)
    run_watch_loop(
        tmp_path,
        _eval_config(tmp_path),
        FAST_PROFILE,
        GAME,
        single_pass=True,
        poll_interval=0.01,
        on_member_complete=read_while_busy,
        execution=execution if parallel else None,
        worker_setup=_fast_worker_setup if parallel else None,
    )
    versions = [row[0] for row in seen]
    assert versions == [1, 2] or (parallel and versions == [2])
    for version, status, before, after in seen:
        assert status["current_lag"] == status["final_post_training_lag"] == 2 - version
        assert status["caught_up"] is (version == 2)
        assert status["samples"] == 2
        assert before == after == samples.read_bytes()


def test_live_lag_retries_without_a_report_hook_or_new_publish(tmp_path, monkeypatch):
    import time

    _build_watched_run(tmp_path, k_total=2)
    play = eval_run._play_pending_cell
    report = eval_run._LivenessMonitor.report
    attempts = []

    def fail_first_refresh(self, *, write=True):
        if eval_run.eval_lag(tmp_path, 2) == 1:
            attempts.append(1)
            if len(attempts) == 1:
                raise OSError("temporary write failure")
        return report(self, write=write)

    def pause_before_next_member(run_dir, run_id, config, game, profile, parsed, *rest):
        if parsed.candidate_version == 2 and len(attempts) < 2:
            deadline = time.monotonic() + 5
            while len(attempts) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(attempts) == 2
        return play(run_dir, run_id, config, game, profile, parsed, *rest)

    monkeypatch.setattr(eval_run._LivenessMonitor, "report", fail_first_refresh)
    monkeypatch.setattr(eval_run, "_play_pending_cell", pause_before_next_member)
    run_watch_loop(
        tmp_path, _eval_config(tmp_path), FAST_PROFILE, GAME, single_pass=True, poll_interval=0.01
    )
    assert len(attempts) == 2


def test_liveness_is_readable_and_refreshed_while_the_harness_is_live(tmp_path):
    import time

    _build_watched_run(tmp_path, k_total=3, versions=[1, 2])
    (tmp_path / "eval").mkdir()
    with eval_run._writer_lock(tmp_path):  # a live harness holds the lock
        with eval_run._monitor_liveness(tmp_path, 3, 0.01, eval_device="cpu") as monitor:
            path = tmp_path / "eval" / "liveness.json"
            assert json.loads(path.read_text())["samples"] == 2  # written at start
            _write_checkpoint(checkpoint_dir(tmp_path), GAME, version=3, seed=3)
            deadline = time.monotonic() + 5
            while json.loads(path.read_text())["samples"] < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert json.loads(path.read_text())["samples"] == 3  # refreshed mid-run
            assert len(monitor.samples) == 3
            before = path.read_bytes()
            report = eval_run.build_liveness_report(tmp_path)  # lock-free read
            assert report["samples"] == 3 and report["current_lag"] == 3
            assert path.read_bytes() == before  # the read path wrote nothing
            with pytest.raises(eval_run.EvalWriterBusyError):
                eval_run.build_liveness_report(
                    tmp_path, throughput_windows=_throughput_windows(), eval_device="cpu"
                )


def test_metrics_tail_skips_torn_lines_and_reads_incrementally(tmp_path):
    _build_watched_run(tmp_path, k_total=2)
    learner = EpochMetricsWriter(tmp_path, "learner")
    learner.append({"kind": CHECKPOINT_PUBLISHED_KIND, "model_version": 1, "timestamp": 5.0})
    (path,) = (tmp_path / "metrics").glob("learner-*.jsonl")
    with path.open("a") as stream:
        stream.write('{"kind":"checkpoint_published","model_ver')  # append in flight
    tail = eval_run._MetricsTail(tmp_path, 2)
    assert tail.poll().publish_timestamps() == {1: 5.0}
    assert eval_run._publish_timestamps(tmp_path, 2) == {1: 5.0}
    with path.open("a") as stream:
        stream.write('sion":2,"timestamp":9.0}\n')
    assert tail.poll().publish_timestamps() == {1: 5.0, 2: 9.0}
    assert tail.offsets[path] == path.stat().st_size


def test_monitor_survives_a_sampling_error_and_never_fails_the_run(tmp_path, monkeypatch):
    import time

    _build_watched_run(tmp_path, k_total=2, versions=[1])
    (tmp_path / "eval").mkdir()
    real_sample = eval_run._LivenessMonitor.sample
    failures = []

    def flaky(self):
        if len(failures) < 3:
            failures.append(1)
            raise ValueError("torn metrics line")
        return real_sample(self)

    monkeypatch.setattr(eval_run._LivenessMonitor, "sample", flaky)
    with eval_run._monitor_liveness(tmp_path, 2, 0.01, eval_device="cpu") as monitor:
        deadline = time.monotonic() + 5
        while not monitor.samples and time.monotonic() < deadline:
            time.sleep(0.01)
        assert [s["published_version"] for s in monitor.samples] == [1]  # kept sampling
    assert len(failures) == 3


def test_monitor_retries_a_failed_liveness_report_without_a_new_publish(tmp_path, monkeypatch):
    import time

    _build_watched_run(tmp_path, k_total=2, versions=[1])
    (tmp_path / "eval").mkdir()
    samples = iter([1])
    reports = []

    def one_sample_then_none(self):
        return next(samples, 0)

    def flaky_report(self, *, write=True):
        reports.append(1)
        if len(reports) == 1:  # the report right after the (only) new sample
            raise OSError("transient write failure")

    monkeypatch.setattr(eval_run._LivenessMonitor, "sample", one_sample_then_none)
    monkeypatch.setattr(eval_run._LivenessMonitor, "report", flaky_report)
    with eval_run._monitor_liveness(tmp_path, 2, 0.01, eval_device="cpu"):
        deadline = time.monotonic() + 5
        while len(reports) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        # The failed report after the new sample is retried on a later tick
        # with no new publish -- not deferred to context exit.
        assert len(reports) == 2
        time.sleep(0.1)
        assert len(reports) == 2  # retried once, then idle (nothing pending)
    assert len(reports) == 3  # the forced final report at exit


def test_monitor_stops_reading_metrics_once_every_member_is_sampled(tmp_path, monkeypatch):
    _build_watched_run(tmp_path, k_total=1)
    EpochMetricsWriter(tmp_path, "learner").append(
        {"kind": CHECKPOINT_PUBLISHED_KIND, "model_version": 1, "timestamp": 1.0}
    )
    (tmp_path / "eval").mkdir()
    monitor = eval_run._LivenessMonitor(tmp_path, 1)
    assert monitor.sample() == 1
    polls = []
    monkeypatch.setattr(monitor.tail, "poll", lambda: polls.append(1) or monitor.tail)
    assert monitor.sample() == 0
    assert polls == []


def test_monitor_drops_a_torn_final_sample_on_restart(tmp_path):
    _build_watched_run(tmp_path, k_total=2)
    (tmp_path / "eval").mkdir()
    path = tmp_path / "eval" / "liveness.jsonl"
    path.write_text(
        json.dumps({"published_version": 1, "lag": 1, "timestamp": 1.0, "source": "x"})
        + "\n"
        + '{"published_version": 2, "la'
    )
    monitor = eval_run._LivenessMonitor(tmp_path, 2)
    assert monitor.seen == {1}
    monitor.sample()
    lines = path.read_text().splitlines()
    assert [json.loads(line)["published_version"] for line in lines] == [1, 2]


# --- harness execution: parallel pair workers (design doc §9 "Harness execution") --


def _fast_worker_setup():
    """Picklable worker rebuild of this file's micro game + fast profile."""
    return BlokusDuo(config=MICRO_CONFIG), FAST_PROFILE


def _failing_worker_setup():
    raise RuntimeError("worker setup exploded")


_TWO_WORKERS = eval_run.EvalExecution(workers=2, torch_threads=1)


@pytest.mark.parametrize(
    "fields",
    [{"workers": 0}, {"workers": True}, {"torch_threads": 0}, {"torch_threads": 1.5}],
)
def test_eval_execution_rejects_invalid_settings(fields):
    with pytest.raises(ValueError):
        eval_run.EvalExecution(**fields)


@pytest.mark.parametrize("worker", [False, True], ids=["serial", "pair-worker"])
def test_old_checkpoint_models_are_released_as_members_advance(tmp_path, monkeypatch, worker):
    """Observe real evaluator lifetimes, including references held by cell factories."""
    k = 10
    _build_watched_run(tmp_path, k_total=k)
    config = _eval_config(tmp_path, pairs_per_cell=1)
    live = weakref.WeakKeyDictionary()
    observed = []
    load = eval_agents_module._eval_network_from_bundle
    play = eval_run.play_pairs

    def track_load(bundle, game, device):
        evaluator, version = load(bundle, game, device)
        live[evaluator] = version
        return evaluator, version

    def track_play(game, candidate, opponent, **kwargs):
        version = int(candidate(0).name.rsplit("-", 1)[1])
        observed.append((version, tuple(live.values())))
        return play(game, candidate, opponent, **kwargs)

    monkeypatch.setattr(eval_agents_module, "_eval_network_from_bundle", track_load)
    monkeypatch.setattr(eval_run, "play_pairs", track_play)
    versions = tuple(range(1, k + 1))
    if worker:
        # Run the worker body here so that the weak references measure its own cache.
        tasks, results = queue.Queue(), queue.Queue()
        for version in versions:
            for cid in required_cell_ids(
                version, FAST_PROFILE, versions, k, config.forms, eval_sims=config.eval_sims
            ):
                tasks.put((cid, version, 0))
        tasks.put(None)
        eval_run._pair_worker_main(
            _fast_worker_setup,
            str(checkpoint_dir(tmp_path)),
            config.device,
            config.eval_sims,
            config.eval_seed,
            None,
            os.getppid(),
            tasks,
            results,
        )
        assert results.get_nowait()[0] == "ready"
        while not results.empty():
            message = results.get_nowait()
            assert message[0] == "pair", message
    else:
        result = run_watch_loop(tmp_path, config, FAST_PROFILE, GAME, single_pass=True)
        assert result.completed_members == versions

    assert {version for version, _ in observed} == set(versions)
    # A full member has one candidate and at most three distinct historical opponents.
    assert max(len(held) for _, held in observed) <= 4
    for version, held in observed:
        opponents = eval_agents_module.historical_opponents(versions, version, k_total=k)
        assert version in held and set(held) <= {version, *opponents}
        assert len(held) == len(set(held))


def test_parallel_watch_loop_stores_byte_identical_cells_to_the_serial_loop(tmp_path):
    serial_dir, parallel_dir = tmp_path / "serial", tmp_path / "parallel"
    for run_dir in (serial_dir, parallel_dir):
        _build_watched_run(run_dir, k_total=2)

    serial = run_watch_loop(
        serial_dir, _eval_config(serial_dir), FAST_PROFILE, GAME, single_pass=True
    )
    parallel = run_watch_loop(
        parallel_dir,
        _eval_config(parallel_dir),
        FAST_PROFILE,
        GAME,
        single_pass=True,
        execution=_TWO_WORKERS,
        worker_setup=_fast_worker_setup,
    )

    assert parallel.completed_members == serial.completed_members == (1, 2)
    assert parallel.pairs_played == serial.pairs_played
    assert _cell_bytes(parallel_dir) == _cell_bytes(serial_dir)
    execution = eval_run.read_eval_execution(parallel_dir)
    if hasattr(os, "sched_getaffinity"):
        assert execution.pop("cpu_ids") == sorted(os.sched_getaffinity(0))
    assert execution | {"launched_at": None} == {
        "device": "cpu",
        "workers": 2,
        "torch_threads": 1,
        "launched_at": None,
    }


def test_parallel_kill_mid_poll_then_relaunch_matches_an_uninterrupted_run(tmp_path, monkeypatch):
    baseline_dir, killed_dir = tmp_path / "baseline", tmp_path / "killed"
    for run_dir in (baseline_dir, killed_dir):
        _build_watched_run(run_dir, k_total=1)
    run_watch_loop(baseline_dir, _eval_config(baseline_dir), FAST_PROFILE, GAME, single_pass=True)

    real_append = eval_run.append_pair_record
    calls = {"n": 0}

    def flaky_append(path, record):
        calls["n"] += 1
        if calls["n"] > 3:
            raise RuntimeError("simulated kill mid-poll")
        return real_append(path, record)

    monkeypatch.setattr(eval_run, "append_pair_record", flaky_append)
    with pytest.raises(RuntimeError, match="simulated kill mid-poll"):
        run_watch_loop(
            killed_dir,
            _eval_config(killed_dir),
            FAST_PROFILE,
            GAME,
            single_pass=True,
            execution=_TWO_WORKERS,
            worker_setup=_fast_worker_setup,
        )
    monkeypatch.undo()

    relaunch = run_watch_loop(
        killed_dir,
        _eval_config(killed_dir),
        FAST_PROFILE,
        GAME,
        single_pass=True,
        execution=_TWO_WORKERS,
        worker_setup=_fast_worker_setup,
    )
    assert relaunch.completed_members == (1,)
    assert _cell_bytes(killed_dir) == _cell_bytes(baseline_dir)


def test_parallel_watch_loop_reports_members_in_ascending_order_only(tmp_path):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=3)
    calls: list[int] = []
    run_watch_loop(
        run_dir,
        _eval_config(run_dir),
        FAST_PROFILE,
        GAME,
        single_pass=True,
        on_member_complete=calls.append,
        execution=_TWO_WORKERS,
        worker_setup=_fast_worker_setup,
    )
    assert calls == sorted(calls) and calls[-1] == 3
    assert len(calls) == len(set(calls))


def test_parallel_worker_failure_stops_the_harness_loudly(tmp_path):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=1)
    with pytest.raises(eval_run.EvalWorkerError, match="worker setup exploded"):
        run_watch_loop(
            run_dir,
            _eval_config(run_dir),
            FAST_PROFILE,
            GAME,
            single_pass=True,
            execution=_TWO_WORKERS,
            worker_setup=_failing_worker_setup,
        )
    # The writer lock was released: an ordinary relaunch scores the member.
    result = run_watch_loop(run_dir, _eval_config(run_dir), FAST_PROFILE, GAME, single_pass=True)
    assert result.completed_members == (1,)


def test_parallel_execution_requires_a_worker_setup(tmp_path):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=1)
    with pytest.raises(ValueError, match="worker_setup"):
        run_watch_loop(
            run_dir,
            _eval_config(run_dir),
            FAST_PROFILE,
            GAME,
            single_pass=True,
            execution=_TWO_WORKERS,
        )


def _pair_record(index: int) -> PairRecord:
    return PairRecord(
        pair_index=index,
        pair_seed=index,
        score_a=0.5,
        games=(GameRecordSnapshot(plies=3, opening=0), GameRecordSnapshot(plies=3, opening=1)),
    )


def test_cell_appender_appends_strictly_in_pair_order(tmp_path, monkeypatch):
    appended: list[int] = []
    monkeypatch.setattr(
        eval_run, "append_pair_record", lambda path, record: appended.append(record.pair_index)
    )
    appender = eval_run._CellAppender(tmp_path, "cell", start=1, stop=5)

    assert appender.add(_pair_record(3)) == 0
    assert appender.add(_pair_record(2)) == 0
    assert appender.add(_pair_record(1)) == 3
    assert appended == [1, 2, 3] and not appender.complete
    assert appender.add(_pair_record(4)) == 1
    assert appender.complete
    for bad in (0, 4, 5):
        with pytest.raises(ValueError, match="unexpected pair index"):
            appender.add(_pair_record(bad))


def test_pair_worker_pool_cleans_up_when_a_later_worker_fails_to_start(monkeypatch):
    events: list[str] = []

    class FakeQueue:
        def cancel_join_thread(self):
            events.append("cancel")

        def close(self):
            events.append("queue-close")

    class FakeProcess:
        count = 0

        def __init__(self, *, name, **_):
            self.name = name
            self.started = False
            self.exitcode = None

        def start(self):
            FakeProcess.count += 1
            if FakeProcess.count == 2:
                raise OSError("cannot fork")
            self.started = True

        def is_alive(self):
            return self.started

        def terminate(self):
            events.append(f"terminate {self.name}")

        def join(self, timeout=None):
            assert self.started, "joined a process that never started"
            events.append(f"join {self.name}")

    class FakeContext:
        Queue = FakeQueue
        Process = FakeProcess

    monkeypatch.setattr(eval_run.multiprocessing, "get_context", lambda _: FakeContext())
    with pytest.raises(OSError, match="cannot fork"):
        eval_run._PairWorkerPool(
            2,
            _fast_worker_setup,
            ckpt_dir=Path("ckpt"),
            device="cpu",
            eval_sims=1,
            eval_seed=0,
            torch_threads=1,
        )
    assert "terminate eval-pair-worker-0" in events
    assert "join eval-pair-worker-0" in events
    assert events.count("queue-close") == 2
    assert not any("worker-1" in event for event in events)


def test_serial_launch_records_its_execution_and_restores_torch_threads(tmp_path):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=1)
    before = torch.get_num_threads()
    run_watch_loop(
        run_dir,
        _eval_config(run_dir),
        FAST_PROFILE,
        GAME,
        single_pass=True,
        execution=eval_run.EvalExecution(torch_threads=1),
    )
    record = eval_run.read_eval_execution(run_dir)
    assert (record["device"], record["workers"], record["torch_threads"]) == ("cpu", 1, 1)
    assert torch.get_num_threads() == before


def test_bench_candidate_with_workers_plays_the_same_sample(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    _build_watched_run(run_dir, k_total=2)
    config = _eval_config(run_dir, pairs_per_cell=3)
    serial = bench_candidate(run_dir, config, FAST_PROFILE, GAME, n_pairs=2)
    submitted: list[tuple[str, int]] = []
    real_submit = eval_run._PairWorkerPool.submit

    def recording_submit(self, cell_id, version, pair_index):
        submitted.append((cell_id, pair_index))
        real_submit(self, cell_id, version, pair_index)

    monkeypatch.setattr(eval_run._PairWorkerPool, "submit", recording_submit)
    parallel = bench_candidate(
        run_dir,
        config,
        FAST_PROFILE,
        GAME,
        n_pairs=2,
        execution=_TWO_WORKERS,
        worker_setup=_fast_worker_setup,
    )
    by_cell: dict[str, list[int]] = {}
    for cell_id, pair_index in submitted:
        by_cell.setdefault(cell_id, []).append(pair_index)
    assert len(by_cell) == serial.cells_benched
    assert all(sorted(indices) == [0, 1] for indices in by_cell.values())
    assert (parallel.workers, parallel.torch_threads) == (2, 1)
    assert serial.workers == 1
    assert parallel.games_played == serial.games_played == serial.cells_benched * 2 * 2
    assert parallel.pair_records_sha256 == serial.pair_records_sha256
    assert parallel.projected_hours_per_checkpoint == pytest.approx(
        parallel.games_per_checkpoint * parallel.seconds_per_game / 3600.0
    )
    assert not (run_dir / "eval").exists()


@pytest.mark.parametrize("field, value", [("eval_workers", 0), ("eval_torch_threads", None)])
def test_liveness_throughput_requires_the_on_arm_execution(field, value):
    windows = _throughput_windows()
    windows["harness_on"][field] = value
    with pytest.raises(ValueError, match="eval_workers and eval_torch_threads"):
        eval_run.compare_liveness_throughput(
            windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS
        )


def test_liveness_throughput_is_insufficient_under_a_different_launch_execution():
    windows = _throughput_windows(120)
    matched = eval_run.compare_liveness_throughput(
        windows,
        eval_device="cpu",
        throughput_counts=_UNIT_COUNTS,
        eval_execution={"device": "cpu", "workers": 1, "torch_threads": 6},
    )
    assert matched["throughput_breached"] is True
    mismatched = eval_run.compare_liveness_throughput(
        windows,
        eval_device="cpu",
        throughput_counts=_UNIT_COUNTS,
        eval_execution={"device": "cpu", "workers": 4, "torch_threads": 3},
    )
    assert mismatched["throughput_breached"] is None
    assert mismatched["throughput_degradation"] is None
    assert mismatched["throughput_reason"].startswith("insufficient_data")


def test_liveness_report_judges_the_ab_against_the_latest_launch_execution(tmp_path):
    _build_watched_run(tmp_path, k_total=1)
    windows = _watched_windows(tmp_path, 120)
    report = eval_run.build_liveness_report(tmp_path, throughput_windows=windows, eval_device="cpu")
    assert report["throughput_breached"] is True
    eval_run.write_eval_execution(tmp_path, device="cpu", workers=4, torch_threads=3)
    report = eval_run.build_liveness_report(tmp_path, eval_device="cpu")
    assert report["throughput_breached"] is None


@pytest.mark.parametrize("mode", ["--report", "--plateau", "--liveness"])
@pytest.mark.parametrize(
    "flag", [["--workers", "2"], ["--torch-threads", "2"], ["--pairs-per-worker", "3"]]
)
def test_execution_flags_apply_to_launch_and_bench_only(mode, flag, capsys):
    with pytest.raises(SystemExit) as excinfo:
        run_eval.main(["unused.json", mode, *flag])
    assert excinfo.value.code == 2
    assert "launch/--bench only" in capsys.readouterr().err


def test_registry_eval_worker_setup_is_picklable_and_rebuilds_game_and_profile(tmp_path):
    _build_watched_run(tmp_path, k_total=1)
    # Round-trips our own freshly built object -- the spawn boundary it must cross.
    setup = pickle.loads(pickle.dumps(build_eval_worker_setup(read_stored_config(tmp_path).run)))
    game, profile = setup()
    assert game.policy_shape == GAME.policy_shape
    assert profile == build_eval_profile("blokus_duo")


def _allocated_windows():
    windows = _throughput_windows(120)
    for arm in ("harness_off", "harness_on"):
        windows[arm]["training_cpu_ids"] = [0, 1]
    windows["harness_on"]["eval_cpu_ids"] = [2, 3]
    return windows


def test_observed_cpu_allocation_must_match_launch(monkeypatch, tmp_path):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {3, 2}, raising=False)
    execution = eval_run.write_eval_execution(tmp_path, device="cpu", workers=1, torch_threads=6)
    assert eval_run.read_eval_execution(tmp_path)["cpu_ids"] == [2, 3]

    def compare(windows):
        return eval_run.compare_liveness_throughput(
            windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS, eval_execution=execution
        )

    assert compare(_allocated_windows())["throughput_breached"] is True
    assert compare(_throughput_windows())["throughput_breached"] is None
    execution["cpu_ids"] = [1, 2]
    assert compare(_allocated_windows())["throughput_reason"].startswith("insufficient_data")
    execution["cpu_ids"] = [2, 3.0]
    with pytest.raises(ValueError, match="cpu_ids"):
        compare(_allocated_windows())
    del execution["cpu_ids"]
    assert compare(_allocated_windows())["throughput_breached"] is None
    assert compare(_throughput_windows())["throughput_reason"] is None


@pytest.mark.parametrize("invalid", [[], None, [True], [-1], [2, 1], [1, 1], [1.0], "0,1"])
def test_recorded_cpu_sets_require_sorted_distinct_integer_ids(invalid):
    windows = _allocated_windows()
    windows["harness_on"]["eval_cpu_ids"] = invalid
    with pytest.raises(ValueError, match="cpu_ids"):
        eval_run.compare_liveness_throughput(
            windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS
        )


@pytest.mark.parametrize("problem", ["changed", "missing", "float", "no_eval"])
def test_cpu_allocation_must_be_complete_and_stable(problem):
    windows = _allocated_windows()
    if problem == "changed":
        windows["harness_off"]["training_cpu_ids"] = [0, 1, 2]
    elif problem == "missing":
        del windows["harness_on"]["training_cpu_ids"]
    elif problem == "float":
        windows["harness_on"]["training_cpu_ids"] = [0, 1.0]
    else:
        del windows["harness_on"]["eval_cpu_ids"]
    with pytest.raises(ValueError, match="cpu_ids"):
        eval_run.compare_liveness_throughput(
            windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS
        )
