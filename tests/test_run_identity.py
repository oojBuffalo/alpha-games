"""Run identity: ``core/run_identity.py`` (§12 M3, issue #63).

Four layers:

1. **``RuntimeConfig``/``LaunchConfig`` schema.** Round-trips losslessly,
   rejects unknown/missing/malformed keys (its own launcher-only keys and,
   transitively through ``RunConfig.from_dict``, every embedded protocol
   key), and enforces its own ``schema_version`` pin.
2. **Classification completeness.** Every leaf field of a real
   ``LaunchConfig`` is classified; the exact material/non-material split the
   design constraints pin is asserted field by field; an unclassified leaf
   is a loud error, never a silent default; ``device`` is diffed by kind,
   never by index.
3. **Identity + provenance.** ``run_id`` is filesystem-safe and
   launch-unique; ``write_provenance``/``read_stored_config``/
   ``read_run_record`` round-trip.
4. **Resume/fork resolution.** A resume with an unchanged config proceeds
   unchanged; a resume with a non-material difference proceeds and reports
   it; a resume with any material difference refuses, naming every
   offending field, with **no override** anywhere in this module's surface;
   a fork never diffs, always gets a fresh identity, and never touches the
   parent's files.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from pathlib import Path

import pytest

from core.run_identity import (
    LAUNCH_SCHEMA_VERSION,
    STORAGE_POLICY_D12_DROP,
    LaunchConfig,
    Lineage,
    MaterialConfigDiffError,
    RunRecord,
    RuntimeConfig,
    UnclassifiedFieldError,
    compute_config_hash,
    compute_document_hash,
    device_kind,
    diff_launch_configs,
    generate_run_id,
    load_launch_config,
    read_run_record,
    read_stored_config,
    read_stored_config_document,
    resolve_fork,
    resolve_resume,
    run_root,
    write_provenance,
)
from core.runconfig import MICRO_RUN_CONFIG_PATH, RunConfig

ROOT = Path(__file__).resolve().parent.parent

# A genuine schema-v1 stored ``config.json``: ``configs/blokus_duo.json`` as the
# M3-era code (main at 2026-08-24, the acceptance-run tree) parsed and wrote it
# through ``write_provenance`` -- no ``self_play.leaf_batch_size``, and no
# evaluation-protocol stamps either (those arrived with M4).
V1_CONFIG_FIXTURE = ROOT / "tests" / "fixtures" / "run_identity" / "config_v1.json"

# ``compute_config_hash`` of that config as the same M3-era code computed it at
# launch -- the digest whose first 12 hex chars a real run id of that era ends in.
V1_LAUNCH_TIME_HASH = "1f18e71e6f6b73f649e2d2c05107aca832773dd88d56de9a6e8964ad8ff536a3"

# A genuine schema-v2 stored ``config.json``: ``configs/blokus_duo.json`` as the
# batched-leaf-inference branch (at commit c77fd68) parsed and wrote it through
# ``write_provenance`` -- ``self_play.leaf_batch_size`` present, no
# playout-cap-randomization keys.
V2_CONFIG_FIXTURE = ROOT / "tests" / "fixtures" / "run_identity" / "config_v2.json"

# The five ``self_play`` keys schema v3 adds, and the values a document of an
# older schema migrates to: PCR off, the D6 scalars as inert defaults.
PCR_OFF_DEFAULTS = {
    "playout_cap_randomization": False,
    "pcr_mid_sims": 256,
    "pcr_fast_sims": 64,
    "pcr_mid_probability": 0.25,
    "pcr_full_plies": 2,
}


def _base_raw():
    """The pinned micro config, doc keys stripped, as a fresh mutable dict."""
    raw = json.loads(MICRO_RUN_CONFIG_PATH.read_text())
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def _launch_raw(**launch_overrides):
    """The micro config plus a valid launcher block, with optional overrides."""
    raw = _base_raw()
    raw["num_actors"] = 4
    raw["device"] = "cuda"
    raw["schema_version"] = LAUNCH_SCHEMA_VERSION
    raw["runtime"] = {
        "refresh_poll_interval": 1.0,
        "pacing_poll_interval": 1.0,
        "ceiling_poll_interval": 1.0,
    }
    raw.update(launch_overrides)
    return raw


def _launch_config(**launch_overrides) -> LaunchConfig:
    return LaunchConfig.from_dict(_launch_raw(**launch_overrides))


# ==============================================================================
# 1. RuntimeConfig / LaunchConfig schema
# ==============================================================================


def test_runtime_config_round_trips():
    rt = RuntimeConfig(
        refresh_poll_interval=2.0, pacing_poll_interval=3.0, ceiling_poll_interval=4.0
    )
    assert RuntimeConfig.from_dict(rt.to_dict()) == rt


def test_runtime_config_rejects_non_positive_interval():
    with pytest.raises(ValueError, match="must be > 0"):
        RuntimeConfig(
            refresh_poll_interval=0.0, pacing_poll_interval=1.0, ceiling_poll_interval=1.0
        )


def test_runtime_config_unknown_and_missing_keys_rejected():
    with pytest.raises(ValueError, match="unknown config keys"):
        RuntimeConfig.from_dict(
            {
                "refresh_poll_interval": 1.0,
                "pacing_poll_interval": 1.0,
                "ceiling_poll_interval": 1.0,
                "extra": 1.0,
            }
        )
    with pytest.raises(ValueError, match="missing config keys"):
        RuntimeConfig.from_dict({"refresh_poll_interval": 1.0})


def test_launch_config_round_trips():
    lc = _launch_config()
    assert LaunchConfig.from_dict(lc.to_dict()) == lc
    assert isinstance(lc.run, RunConfig)


def test_launch_config_missing_launcher_key_is_rejected():
    raw = _launch_raw()
    del raw["num_actors"]
    with pytest.raises(ValueError, match=r"missing config keys \['num_actors'\]"):
        LaunchConfig.from_dict(raw)


def test_launch_config_unknown_top_level_key_is_rejected():
    """A stray key falls through to ``RunConfig.from_dict``'s own strict check."""
    raw = _launch_raw()
    raw["num_actorz"] = 4  # typo -- not a launcher key, not a RunConfig key
    with pytest.raises(ValueError, match="unknown config keys"):
        LaunchConfig.from_dict(raw)


def test_launch_config_schema_version_mismatch_rejected():
    raw = _launch_raw(schema_version=LAUNCH_SCHEMA_VERSION + 1)
    with pytest.raises(ValueError, match="schema_version mismatch"):
        LaunchConfig.from_dict(raw)


def test_launch_config_num_actors_must_be_positive():
    with pytest.raises(ValueError, match="num_actors"):
        _launch_config(num_actors=0)


def test_launch_config_device_must_be_non_empty():
    with pytest.raises(ValueError, match="device"):
        _launch_config(device="")


def test_load_launch_config_reads_a_file(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(_launch_raw()))
    lc = load_launch_config(path)
    assert lc == _launch_config()


def test_load_launch_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_launch_config(tmp_path / "nope.json")


def test_documentation_keys_are_ignored():
    raw = _launch_raw()
    raw["_note"] = "a comment"
    assert LaunchConfig.from_dict(raw) == _launch_config()


# ==============================================================================
# 2. Classification completeness + the material/non-material split
# ==============================================================================


def test_a_real_launch_config_is_fully_classified():
    """No UnclassifiedFieldError against a real config diffed with itself."""
    lc = _launch_config()
    diff = diff_launch_configs(lc, lc)
    assert diff.material == {}
    assert diff.non_material == {}


# Excluded from the generic round-trip battery below because this repo has
# no *second* schema-valid value to switch to: "game" (only blokus_duo
# declares GAME_CONFIGS -- see core.runconfig), "training.checkpoint_selection"
# (CHECKPOINT_SELECTIONS == ("final",) only), and "schema_version" (any other
# value is rejected by LaunchConfig.from_dict itself, before a diff is ever
# computed -- exactly the module docstring's documented behavior). Each gets
# its own direct classification-map assertion instead, below.
MATERIAL_FIELDS = (
    "game_config",
    "run_seed",
    "self_play.sims",
    "self_play.k_temp",
    "self_play.dirichlet_eps",
    "self_play.dirichlet_alpha_numerator",
    "self_play.root_noise",
    "self_play.leaf_batch_size",
    "self_play.playout_cap_randomization",
    "self_play.pcr_mid_sims",
    "self_play.pcr_fast_sims",
    "self_play.pcr_mid_probability",
    "self_play.pcr_full_plies",
    "training.games",
    "training.learner_steps",
    "training.steps_per_game",
    "training.batch_size",
    "training.replay_window",
    "training.learning_rate",
    "training.warmup_steps",
    "training.cosine_total_steps",
    "training.aux_loss_weight",
    "training.publish_interval",
    "training.checkpoint_count",
    "training.replay_warmup_positions",
    "num_actors",
)

NON_MATERIAL_FIELDS = (
    "name",
    "run_dir",
    "evaluation.agent_form",
    "evaluation.sims",
    "evaluation.root_noise",
    "evaluation.move_selection",
    "evaluation.opponent",
    "evaluation.n_pairs",
    "evaluation.eval_seed",
    "evaluation.min_score_rate",
    "loss_predicates.head_window_steps",
    "loss_predicates.tail_window_steps",
    "loss_predicates.policy_max_ratio",
    "loss_predicates.value_max_ratio",
    "throughput.warmup_games",
    "throughput.measure_games",
    "throughput.projection_sims",
    "throughput.projection_plies_per_game",
    "throughput.min_projected_games_per_hour",
    "throughput.min_measured_games_per_hour",
    "runtime.refresh_poll_interval",
    "runtime.pacing_poll_interval",
    "runtime.ceiling_poll_interval",
)


def _flat(lc: LaunchConfig) -> dict:
    from core.run_identity import _flatten

    return _flatten(lc.to_dict())


def _get_dotted(raw: dict, path: str):
    node = raw
    for part in path.split("."):
        node = node[part]
    return node


def _bump(value):
    """Return a value that compares unequal to ``value`` but keeps its type."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1
    if isinstance(value, str):
        return value + "-changed"
    raise TypeError(f"cannot bump {value!r}")


def _override_pcr_on(raw: dict) -> None:
    """Turn playout-cap randomization on in place, keeping the config valid.

    The flag alone is not schema-valid on the micro base: PCR on needs
    ``sims`` above the mid tier, so the always-full budget moves with it.

    Args:
        raw: A launch-config dict, mutated in place.
    """
    raw["self_play"]["playout_cap_randomization"] = True
    raw["self_play"]["sims"] = 512


def _override_training_games(raw: dict) -> None:
    raw["training"]["games"] += 1
    raw["training"]["learner_steps"] = raw["training"]["games"] * raw["training"]["steps_per_game"]


def _override_training_learner_steps(raw: dict) -> None:
    raw["training"]["learner_steps"] += 1
    raw["training"]["games"] = raw["training"]["learner_steps"] // raw["training"]["steps_per_game"]
    raw["training"]["learner_steps"] = raw["training"]["games"] * raw["training"]["steps_per_game"]


def _override_training_steps_per_game(raw: dict) -> None:
    raw["training"]["steps_per_game"] += 1
    raw["training"]["learner_steps"] = raw["training"]["games"] * raw["training"]["steps_per_game"]


# Fields whose only other schema-valid value needs picking deliberately
# (a unit-interval range, a small fixed enum, or a cross-field coherence
# identity in core.runconfig.TrainingConfig) rather than a generic +1/"-changed"
# bump, which would itself fail RunConfig's own validation.
FIELD_OVERRIDES = {
    "game_config": lambda raw: _set_dotted(raw, "game_config", "FULL_CONFIG"),
    "self_play.dirichlet_eps": lambda raw: _set_dotted(raw, "self_play.dirichlet_eps", 0.5),
    "self_play.playout_cap_randomization": _override_pcr_on,
    "self_play.pcr_mid_probability": lambda raw: _set_dotted(
        raw, "self_play.pcr_mid_probability", 0.5
    ),
    "training.games": _override_training_games,
    "training.learner_steps": _override_training_learner_steps,
    "training.steps_per_game": _override_training_steps_per_game,
    "evaluation.move_selection": lambda raw: _set_dotted(
        raw, "evaluation.move_selection", "sample_n"
    ),
    "evaluation.min_score_rate": lambda raw: _set_dotted(raw, "evaluation.min_score_rate", 0.5),
    "loss_predicates.policy_max_ratio": lambda raw: _set_dotted(
        raw, "loss_predicates.policy_max_ratio", 0.5
    ),
    "loss_predicates.value_max_ratio": lambda raw: _set_dotted(
        raw, "loss_predicates.value_max_ratio", 0.5
    ),
}


def _apply_override(raw: dict, path: str) -> None:
    if path in FIELD_OVERRIDES:
        FIELD_OVERRIDES[path](raw)
    else:
        _set_dotted(raw, path, _bump(_get_dotted(raw, path)))


@pytest.mark.parametrize("path", MATERIAL_FIELDS)
def test_changing_a_material_field_is_refused_on_resume(path):
    new_raw = _launch_raw()
    _apply_override(new_raw, path)
    new_lc = LaunchConfig.from_dict(new_raw)
    diff = diff_launch_configs(_launch_config(), new_lc)
    assert path in diff.material, f"{path} was not classified material"
    assert path not in diff.non_material


@pytest.mark.parametrize("path", NON_MATERIAL_FIELDS)
def test_changing_a_non_material_field_proceeds_on_resume(path):
    new_raw = _launch_raw()
    _apply_override(new_raw, path)
    new_lc = LaunchConfig.from_dict(new_raw)
    diff = diff_launch_configs(_launch_config(), new_lc)
    assert path in diff.non_material, f"{path} was not classified non-material"
    assert path not in diff.material


def test_game_field_is_material_documented_judgment_call():
    """No second adapter declares GAME_CONFIGS today (only blokus_duo), so this
    field cannot be exercised through a real from_dict round trip -- asserted
    directly against the classification map instead."""
    from core.run_identity import FIELD_CLASSIFICATION, MATERIAL

    assert FIELD_CLASSIFICATION["game"] == MATERIAL


def test_schema_version_field_is_material_and_enforced_at_parse_time():
    from core.run_identity import FIELD_CLASSIFICATION, MATERIAL

    assert FIELD_CLASSIFICATION["schema_version"] == MATERIAL
    # A stored config's schema_version disagreeing with the live one is
    # rejected by LaunchConfig.from_dict itself, before any diff runs.
    raw = _launch_raw(schema_version=LAUNCH_SCHEMA_VERSION + 1)
    with pytest.raises(ValueError, match="schema_version mismatch"):
        LaunchConfig.from_dict(raw)


def _set_dotted(raw: dict, path: str, value) -> None:
    """Set a dotted path inside a nested-dict config, in place."""
    parts = path.split(".")
    node = raw
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value


def test_device_kind_extraction():
    assert device_kind("cpu") == "cpu"
    assert device_kind("cuda") == "cuda"
    assert device_kind("cuda:0") == "cuda"
    assert device_kind("CUDA:1") == "cuda"
    assert device_kind("mps") == "mps"


def test_device_is_diffed_by_kind_not_by_index():
    old = _launch_config(device="cuda:0")
    same_kind = _launch_config(device="cuda:1")
    diff = diff_launch_configs(old, same_kind)
    assert "device" not in diff.material
    assert diff.non_material.get("device") == ("cuda:0", "cuda:1")

    different_kind = _launch_config(device="cpu")
    diff2 = diff_launch_configs(old, different_kind)
    assert diff2.material.get("device") == ("cuda:0", "cpu")


def test_unclassified_field_is_a_loud_error(monkeypatch):
    import core.run_identity as ri

    patched = dict(ri.FIELD_CLASSIFICATION)
    del patched["num_actors"]
    monkeypatch.setattr(ri, "FIELD_CLASSIFICATION", patched)

    old = _launch_config(num_actors=4)
    new = _launch_config(num_actors=5)
    with pytest.raises(UnclassifiedFieldError, match="num_actors"):
        diff_launch_configs(old, new)


def test_checkpoint_selection_is_material_documented_judgment_call():
    """Named explicitly: conservative, not one of the issue's enumerated examples."""
    from core.run_identity import FIELD_CLASSIFICATION, MATERIAL

    assert FIELD_CLASSIFICATION["training.checkpoint_selection"] == MATERIAL


def test_evaluation_and_loss_predicates_and_throughput_are_non_material():
    """Documented judgment call: these protocols are read by separate, later
    tooling and have no causal effect on what an M3 run's actors/learner
    produce."""
    from core.run_identity import FIELD_CLASSIFICATION, NON_MATERIAL

    for prefix in ("evaluation.", "loss_predicates.", "throughput."):
        for key, value in FIELD_CLASSIFICATION.items():
            if key.startswith(prefix):
                assert value == NON_MATERIAL, key


# ==============================================================================
# 3. Identity + provenance
# ==============================================================================


_RUN_ID_SAFE = re.compile(r"^[A-Za-z0-9._-]+$")


def test_generate_run_id_is_filesystem_safe():
    lc = _launch_config()
    run_id = generate_run_id(lc, now=1_700_000_000.123456)
    assert _RUN_ID_SAFE.match(run_id)
    assert "/" not in run_id


def test_generate_run_id_is_deterministic_given_now_and_config():
    lc = _launch_config()
    a = generate_run_id(lc, now=1_700_000_000.0)
    b = generate_run_id(lc, now=1_700_000_000.0)
    assert a == b


def test_generate_run_id_differs_across_timestamps_and_configs():
    lc = _launch_config()
    a = generate_run_id(lc, now=1_700_000_000.0)
    b = generate_run_id(lc, now=1_700_000_000.5)
    assert a != b

    lc2 = _launch_config(num_actors=8)
    c = generate_run_id(lc2, now=1_700_000_000.0)
    assert a != c


def test_compute_config_hash_is_deterministic_and_content_sensitive():
    lc = _launch_config()
    assert compute_config_hash(lc) == compute_config_hash(_launch_config())
    changed = _launch_config(num_actors=lc.num_actors + 1)
    assert compute_config_hash(lc) != compute_config_hash(changed)


def test_run_root_appends_run_id_to_the_family_root():
    lc = _launch_config()
    root = run_root(lc, "some-run-id")
    assert root == Path(lc.run.run_dir) / "some-run-id"


def test_write_and_read_provenance_round_trips(tmp_path):
    lc = _launch_config(**{})
    lc_raw = _launch_raw()
    lc_raw["run_dir"] = str(tmp_path / "runs")
    lc = LaunchConfig.from_dict(lc_raw)
    root = run_root(lc, "run-abc")
    record = RunRecord(
        run_id="run-abc", created_at="2026-01-01T00:00:00Z", entry_condition={"x": 1}
    )

    write_provenance(root, lc, record)

    assert (root / "config.json").is_file()
    assert (root / "run_record.json").is_file()
    assert read_stored_config(root) == lc
    assert read_run_record(root) == record


def test_run_record_with_lineage_round_trips(tmp_path):
    lc_raw = _launch_raw()
    lc_raw["run_dir"] = str(tmp_path / "runs")
    lc = LaunchConfig.from_dict(lc_raw)
    root = run_root(lc, "fork-run")
    lineage = Lineage(
        parent_run_id="parent-run",
        parent_config_hash="deadbeef",
        parent_run_dir=str(tmp_path / "runs" / "parent-run"),
        forked_at="2026-01-01T00:00:00Z",
    )
    record = RunRecord(
        run_id="fork-run",
        created_at="2026-01-01T00:00:00Z",
        entry_condition={"x": 1},
        lineage=lineage,
    )
    write_provenance(root, lc, record)
    reloaded = read_run_record(root)
    assert reloaded.lineage == lineage
    assert reloaded.lineage.imported_weights_version is None


def test_read_stored_config_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_stored_config(tmp_path / "nope")


# ==============================================================================
# 3b. The versioned stored-config reader (schema v1 -> live)
# ==============================================================================


def _v1_run_dir(
    tmp_path, run_id="blokus_duo-20260825T000000000000-1f18e71e6f6b", fixture=V1_CONFIG_FIXTURE
) -> Path:
    """A run directory carrying a genuine older ``config.json``, byte for byte."""
    root = tmp_path / run_id
    root.mkdir(parents=True)
    (root / "config.json").write_bytes(fixture.read_bytes())
    (root / "run_record.json").write_text(
        json.dumps(
            RunRecord(
                run_id=run_id, created_at="2026-08-25T00:00:00Z", entry_condition={}
            ).to_dict()
        )
    )
    return root


def _m3_launch_document() -> dict:
    """Keep the historical controls fixed when the checked-in profile moves to M5."""
    doc = load_launch_config(ROOT / "configs" / "blokus_duo.json").to_dict()
    doc["self_play"].update(sims=128, playout_cap_randomization=False, leaf_batch_size=1)
    return doc


def test_the_v1_fixture_is_a_genuine_v1_document():
    raw = json.loads(V1_CONFIG_FIXTURE.read_text())
    assert raw["schema_version"] == 1 < LAUNCH_SCHEMA_VERSION
    assert "leaf_batch_size" not in raw["self_play"]


def test_versioned_reader_migrates_a_v1_document_and_returns_it_untouched(tmp_path):
    root = _v1_run_dir(tmp_path)
    raw, lc = read_stored_config_document(root)

    assert raw == json.loads(V1_CONFIG_FIXTURE.read_text())  # as stored, not migrated
    assert lc.schema_version == LAUNCH_SCHEMA_VERSION
    assert lc.run.self_play.leaf_batch_size == 1  # the recorded batch-1 baseline
    assert lc.run.self_play.sims == raw["self_play"]["sims"]
    assert read_stored_config(root) == lc  # the one read path
    # Reading never rewrites the stored document.
    assert (root / "config.json").read_bytes() == V1_CONFIG_FIXTURE.read_bytes()


def test_strict_launch_loader_rejects_the_same_v1_document():
    """The split: a stored v1 document migrates; a v1 *launch* JSON is refused."""
    with pytest.raises(ValueError, match="schema_version mismatch"):
        load_launch_config(V1_CONFIG_FIXTURE)


def test_a_live_version_document_reads_identically_through_both_paths(tmp_path):
    root, lc = _write_run(tmp_path)
    raw, stored = read_stored_config_document(root)
    assert stored == lc == load_launch_config(root / "config.json")
    assert raw == lc.to_dict()


@pytest.mark.parametrize("version", [LAUNCH_SCHEMA_VERSION + 1, 0, True, "1", None])
def test_versioned_reader_rejects_a_version_it_has_no_migration_for(tmp_path, version):
    root, lc = _write_run(tmp_path)
    doc = lc.to_dict()
    doc["schema_version"] = version
    (root / "config.json").write_text(json.dumps(doc))
    # The strict parser's own two errors, and nothing else: a ``true`` that looked
    # up the v1 migration step would fail (or pass) for an unrelated reason.
    expected = "schema_version mismatch|schema_version: expected an int"
    with pytest.raises((ValueError, TypeError), match=expected):
        read_stored_config_document(root)


@pytest.mark.parametrize("value", [8, 1])
def test_a_v1_document_already_carrying_leaf_batch_size_is_rejected_not_overwritten(
    tmp_path, value
):
    """The migration fills what v1 could not say; the key's presence is the error.

    Rejected whatever the value -- including ``1``, the value the migration
    itself would fill: a v1 document cannot carry the key at all.
    """
    root = _v1_run_dir(tmp_path)
    doc = json.loads(V1_CONFIG_FIXTURE.read_text())
    doc["self_play"]["leaf_batch_size"] = value
    (root / "config.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="leaf_batch_size"):
        read_stored_config_document(root)


def test_a_v1_cuda_run_refuses_resume_because_its_actors_ran_fp32(tmp_path):
    """A v1 CUDA actor had no autocast; resuming it now would switch precision."""
    root = _v1_run_dir(tmp_path)
    live = LaunchConfig.from_dict(_m3_launch_document())
    assert live.device == "cuda" and live.run.self_play.leaf_batch_size == 1

    with pytest.raises(MaterialConfigDiffError) as excinfo:
        resolve_resume(root, live)
    assert set(excinfo.value.material) == {"actor_inference_amp"}


def test_a_v1_cpu_run_resumes_under_the_m3_config_and_refuses_a_batched_one(tmp_path):
    """The migrated object serves the material diff: batch 1 matches, batch 4 does not."""
    root = _v1_run_dir(tmp_path)
    doc = json.loads(V1_CONFIG_FIXTURE.read_text())
    doc["device"] = "cpu"
    (root / "config.json").write_text(json.dumps(doc))
    live_raw = _m3_launch_document()
    live_raw["device"] = "cpu"
    live = LaunchConfig.from_dict(live_raw)
    assert live.run.self_play.leaf_batch_size == 1

    assert resolve_resume(root, live).effective_config == live

    live_raw["self_play"]["leaf_batch_size"] = 4
    with pytest.raises(MaterialConfigDiffError) as excinfo:
        resolve_resume(root, LaunchConfig.from_dict(live_raw))
    assert set(excinfo.value.material) == {"self_play.leaf_batch_size"}


def test_the_v2_fixture_is_a_genuine_v2_document():
    raw = json.loads(V2_CONFIG_FIXTURE.read_text())
    assert raw["schema_version"] == 2 < LAUNCH_SCHEMA_VERSION
    assert raw["self_play"]["leaf_batch_size"] == 1
    assert not set(PCR_OFF_DEFAULTS) & set(raw["self_play"])


@pytest.mark.parametrize("fixture", [V1_CONFIG_FIXTURE, V2_CONFIG_FIXTURE], ids=["v1", "v2"])
def test_an_older_document_migrates_to_pcr_off_with_sims_carried_through(tmp_path, fixture):
    """Every run before schema v3 searched each ply at the fixed ``sims``."""
    root = _v1_run_dir(tmp_path, fixture=fixture)
    raw, lc = read_stored_config_document(root)

    assert raw == json.loads(fixture.read_text())  # as stored, not migrated
    assert lc.schema_version == LAUNCH_SCHEMA_VERSION == 4
    migrated = lc.run.self_play
    assert {key: getattr(migrated, key) for key in PCR_OFF_DEFAULTS} == PCR_OFF_DEFAULTS
    assert migrated.sims == raw["self_play"]["sims"] == 128
    assert migrated.leaf_batch_size == 1
    assert (root / "config.json").read_bytes() == fixture.read_bytes()


def test_a_batched_v2_run_keeps_its_leaf_batch_size_through_migration(tmp_path):
    """The v2 -> v3 step must not reset ``leaf_batch_size`` to the v1 default."""
    root = _v1_run_dir(tmp_path, fixture=V2_CONFIG_FIXTURE)
    doc = json.loads(V2_CONFIG_FIXTURE.read_text())
    doc["self_play"]["leaf_batch_size"] = 8
    (root / "config.json").write_text(json.dumps(doc))

    _, lc = read_stored_config_document(root)
    assert lc.run.self_play.leaf_batch_size == 8

    live_raw = _m3_launch_document()
    live_raw["self_play"]["leaf_batch_size"] = 8
    live = LaunchConfig.from_dict(live_raw)
    assert resolve_resume(root, live).effective_config == live


def test_strict_launch_loader_rejects_the_v2_document():
    with pytest.raises(ValueError, match="schema_version mismatch"):
        load_launch_config(V2_CONFIG_FIXTURE)


@pytest.mark.parametrize("fixture", [V1_CONFIG_FIXTURE, V2_CONFIG_FIXTURE], ids=["v1", "v2"])
@pytest.mark.parametrize("key", sorted(PCR_OFF_DEFAULTS))
def test_an_older_document_already_carrying_a_pcr_key_is_rejected_not_overwritten(
    tmp_path, fixture, key
):
    """Refused from v1 as from v2, in words that name no version the file lacks."""
    root = _v1_run_dir(tmp_path, fixture=fixture)
    doc = json.loads(fixture.read_text())
    doc["self_play"][key] = PCR_OFF_DEFAULTS[key]
    (root / "config.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match=f"older than schema 3 .*{key}") as raised:
        read_stored_config_document(root)
    assert "schema_version 2" not in str(raised.value)


@pytest.mark.parametrize("fixture", [V1_CONFIG_FIXTURE, V2_CONFIG_FIXTURE], ids=["v1", "v2"])
def test_a_fixed_sim_run_resumes_under_the_m3_config_and_refuses_a_pcr_one(tmp_path, fixture):
    """An old fixed-sim run dir never continues under the D6 schedule.

    Both sides run on CPU, which isolates the self-play differences: on CUDA
    a schema-v1 run also differs in the material ``actor_inference_amp`` (its
    actors ran float32), so even the matching fixed-sim baseline would not
    resume there.
    """
    root = _v1_run_dir(tmp_path, fixture=fixture)
    doc = json.loads(fixture.read_text())
    doc["device"] = "cpu"
    (root / "config.json").write_text(json.dumps(doc))
    live_raw = _m3_launch_document()
    live_raw["device"] = "cpu"
    live = LaunchConfig.from_dict(live_raw)
    assert live.run.self_play.playout_cap_randomization is False

    assert resolve_resume(root, live).effective_config == live

    pcr_raw = live.to_dict()
    pcr_raw["self_play"].update(sims=512, playout_cap_randomization=True)
    with pytest.raises(MaterialConfigDiffError) as excinfo:
        resolve_resume(root, LaunchConfig.from_dict(pcr_raw))
    assert set(excinfo.value.material) == {
        "self_play.sims",
        "self_play.playout_cap_randomization",
    }

    # The schedule scalars are material on their own, PCR on or off.
    scalars_raw = live.to_dict()
    scalars_raw["self_play"].update(
        pcr_mid_sims=200, pcr_fast_sims=32, pcr_mid_probability=0.5, pcr_full_plies=4
    )
    with pytest.raises(MaterialConfigDiffError) as excinfo:
        resolve_resume(root, LaunchConfig.from_dict(scalars_raw))
    assert set(excinfo.value.material) == {
        "self_play.pcr_mid_sims",
        "self_play.pcr_fast_sims",
        "self_play.pcr_mid_probability",
        "self_play.pcr_full_plies",
    }


# ==============================================================================
# 4. Resume / fork resolution
# ==============================================================================


def _write_run(tmp_path, run_id="run-1", **launch_overrides) -> tuple[Path, LaunchConfig]:
    raw = _launch_raw(**launch_overrides)
    raw["run_dir"] = str(tmp_path / "runs")
    lc = LaunchConfig.from_dict(raw)
    root = run_root(lc, run_id)
    write_provenance(
        root, lc, RunRecord(run_id=run_id, created_at="2026-01-01T00:00:00Z", entry_condition={})
    )
    return root, lc


def test_resolve_resume_with_unchanged_config_proceeds(tmp_path):
    root, lc = _write_run(tmp_path)
    resolution = resolve_resume(root, lc)
    assert resolution.run_id == "run-1"
    assert resolution.run_root == root
    assert resolution.effective_config == lc
    assert resolution.non_material_diff == {}


def test_resolve_resume_with_non_material_diff_proceeds_and_reports(tmp_path):
    root, lc = _write_run(tmp_path)
    new_raw = lc.to_dict()
    new_raw["runtime"]["refresh_poll_interval"] = lc.runtime.refresh_poll_interval + 5.0
    new_lc = LaunchConfig.from_dict(new_raw)

    resolution = resolve_resume(root, new_lc)
    assert resolution.run_id == "run-1"
    assert "runtime.refresh_poll_interval" in resolution.non_material_diff
    assert resolution.effective_config == new_lc


@pytest.mark.parametrize(
    "mutate",
    [
        lambda raw: raw.__setitem__("run_seed", raw["run_seed"] + 1),
        lambda raw: raw.__setitem__("num_actors", raw["num_actors"] + 1),
        lambda raw: raw["self_play"].__setitem__("sims", raw["self_play"]["sims"] + 1),
        lambda raw: raw["training"].__setitem__("batch_size", raw["training"]["batch_size"] + 1),
        lambda raw: raw.__setitem__("device", "cpu"),
    ],
    ids=["run_seed", "num_actors", "sims", "batch_size", "device_kind"],
)
def test_resolve_resume_refuses_on_material_diff_naming_the_field(tmp_path, mutate):
    root, lc = _write_run(tmp_path, device="cuda")
    new_raw = lc.to_dict()
    mutate(new_raw)
    new_lc = LaunchConfig.from_dict(new_raw)

    with pytest.raises(MaterialConfigDiffError) as exc_info:
        resolve_resume(root, new_lc)
    assert exc_info.value.material  # non-empty, names the field(s)


def test_resolve_resume_has_no_override_flag_anywhere_in_its_signature():
    import inspect

    params = inspect.signature(resolve_resume).parameters
    assert "override" not in params
    assert "force" not in params


def _drop_storage_policy(root: Path) -> None:
    """Rewrite ``run_record.json`` as a record written before the D12 drop existed.

    Args:
        root: The run directory.
    """
    path = root / "run_record.json"
    raw = json.loads(path.read_text())
    del raw["storage_policy"]
    path.write_text(json.dumps(raw))


@pytest.mark.parametrize("pcr", [False, True], ids=["fixed-tier", "playout-cap"])
def test_a_run_recorded_before_the_d12_drop_resumes_only_at_a_fixed_tier(tmp_path, pcr):
    """A pre-D12 playout-cap run stored its fast plies, so it must be forked, not resumed.

    Args:
        tmp_path: The pytest temporary directory.
        pcr: Whether the stored run has playout-cap randomization on.
    """
    raw = _launch_raw()
    if pcr:
        _override_pcr_on(raw)
    raw["run_dir"] = str(tmp_path / "old PCR runs")  # a path the shell must quote
    lc = LaunchConfig.from_dict(raw)
    root = run_root(lc, "run-1")
    write_provenance(
        root, lc, RunRecord(run_id="run-1", created_at="2026-01-01T00:00:00Z", entry_condition={})
    )
    assert read_run_record(root).storage_policy == STORAGE_POLICY_D12_DROP
    assert resolve_resume(root, lc).run_id == "run-1"  # a D12 record resumes either way

    _drop_storage_policy(root)
    assert read_run_record(root).storage_policy is None
    if not pcr:
        assert resolve_resume(root, lc).run_id == "run-1"  # every ply stored either way
        return
    with pytest.raises(MaterialConfigDiffError) as excinfo:
        resolve_resume(root, lc)
    assert excinfo.value.material == {"self_play.storage_policy": (None, STORAGE_POLICY_D12_DROP)}
    # The field is derived, not configured, so the message says how to go on.
    assert "recorded before the D12 drop" in str(excinfo.value)
    fork = str(excinfo.value).split("--fork-from=", 1)[1].split(" instead of", 1)[0]
    assert shlex.split(fork) == [str(root)]
    assert resolve_fork(root, lc, now=1_700_000_500.0).run_id != "run-1"  # the way forward


def test_resolve_resume_missing_run_dir_raises(tmp_path):
    lc = _launch_config()
    with pytest.raises(FileNotFoundError):
        resolve_resume(tmp_path / "nope", lc)


def test_resolve_fork_never_diffs_and_gets_a_fresh_identity(tmp_path):
    root, lc = _write_run(tmp_path, run_id="parent-run")
    forked_raw = lc.to_dict()
    forked_raw["run_seed"] = lc.run.run_seed + 999  # material -- forks may change it freely
    forked_lc = LaunchConfig.from_dict(forked_raw)

    resolution = resolve_fork(root, forked_lc, now=1_700_000_500.0)
    assert resolution.run_id != "parent-run"
    assert resolution.run_root != root
    assert resolution.lineage.parent_run_id == "parent-run"
    assert resolution.lineage.parent_config_hash == compute_config_hash(lc)
    assert resolution.lineage.parent_run_dir == str(root)
    assert resolution.lineage.imported_weights_version is None


def test_document_hash_of_a_stored_config_is_its_launch_time_config_hash(tmp_path):
    """``write_provenance`` stores ``to_dict()`` verbatim, so the two hashes agree."""
    root, lc = _write_run(tmp_path)
    raw, _ = read_stored_config_document(root)
    assert compute_document_hash(raw) == compute_config_hash(lc)
    assert compute_document_hash(lc.to_dict()) == compute_config_hash(lc)


def test_fork_from_a_v1_parent_records_the_hash_of_the_document_as_stored(tmp_path):
    """Lineage hashes the parent's file as persisted, never the migrated object."""
    parent = _v1_run_dir(tmp_path)
    stored_bytes = (parent / "config.json").read_bytes()

    resolution = resolve_fork(parent, _launch_config(), now=1_700_000_500.0)
    recorded = resolution.lineage.parent_config_hash

    canonical = json.dumps(json.loads(stored_bytes), sort_keys=True).encode("utf-8")
    assert recorded == hashlib.sha256(canonical).hexdigest()  # the unchanged parent file
    assert recorded == V1_LAUNCH_TIME_HASH  # what the launching code computed
    assert read_run_record(parent).run_id.endswith(f"-{recorded[:12]}")  # the run id's digest
    assert recorded != compute_config_hash(read_stored_config(parent))  # not the migration
    assert (parent / "config.json").read_bytes() == stored_bytes


def test_resolve_fork_never_writes_the_parent_directory(tmp_path):
    root, lc = _write_run(tmp_path, run_id="parent-run")
    before = (root / "config.json").read_text()
    forked_raw = lc.to_dict()
    forked_raw["run_seed"] = lc.run.run_seed + 1
    resolve_fork(root, LaunchConfig.from_dict(forked_raw), now=1_700_000_500.0)
    after = (root / "config.json").read_text()
    assert before == after
    # No sibling file/dir was added to the parent's directory either.
    assert sorted(p.name for p in root.iterdir()) == ["config.json", "run_record.json"]


def test_resolve_fork_missing_parent_raises(tmp_path):
    lc = _launch_config()
    with pytest.raises(FileNotFoundError):
        resolve_fork(tmp_path / "nope", lc)


def test_v3_migration_adds_only_the_verification_floor(tmp_path):
    root, live = _write_run(tmp_path)
    doc = live.to_dict()
    doc["schema_version"] = 3
    path = root / "config.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="min_measured_games_per_hour"):
        read_stored_config_document(root)
    del doc["throughput"]["min_measured_games_per_hour"]
    path.write_text(json.dumps(doc))
    assert read_stored_config_document(root) == (doc, live)
    assert json.loads(path.read_text()) == doc
    with pytest.raises(ValueError, match="schema_version mismatch"):
        load_launch_config(path)


def test_v1_to_m5_resume_reports_all_three_material_changes(tmp_path):
    root = _v1_run_dir(tmp_path)
    doc = load_launch_config(ROOT / "configs" / "blokus_duo.json").to_dict()
    doc["self_play"].update(sims=512, playout_cap_randomization=True, leaf_batch_size=8)
    with pytest.raises(MaterialConfigDiffError) as error:
        resolve_resume(root, LaunchConfig.from_dict(doc))
    assert set(error.value.material) >= {
        "self_play.leaf_batch_size",
        "self_play.playout_cap_randomization",
        "self_play.sims",
    }
