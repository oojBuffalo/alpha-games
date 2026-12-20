"""D12 run totals must survive whole-shard eviction without trusting actor counters."""

import json
from operator import setitem

import pytest

from core.acceptance import verify_acceptance
from core.replay_shard import shard_filename, write_shard
from core.replay_window import ReplayWindow, manifest_path
from tests.test_acceptance_checker import TTT, _game_records, _write_game_shard
from tests.test_m5_acceptance import make_run


@pytest.mark.parametrize("spike", [True, False])
def test_d12_verifies_lifetime_games_after_real_eviction(tmp_path, spike):
    cfg = make_run(tmp_path, production=not spike, spike=spike)
    assert verify_acceptance(tmp_path, TTT, cfg, spike=spike).passed
    shards = tmp_path / "shards"
    window = ReplayWindow(shards, TTT, capacity=12)
    assert len(window.rescan().evicted_shard_ids) == 21
    assert window.positions_stored == 75
    assert window.live_positions == 12
    assert len(list(shards.glob("shard-*.npz"))) == 4
    before = {p: p.read_bytes() for p in shards.rglob("*") if p.is_file()}
    report = verify_acceptance(tmp_path, TTT, cfg, spike=spike)
    assert report.passed, report.render()
    assert "25 ids, stored=75.0 vs 75 samples" in report.render()
    assert before == {p: p.read_bytes() for p in shards.rglob("*") if p.is_file()}


def test_counts_late_publication_and_dangling_payload_once(tmp_path):
    cfg = make_run(tmp_path)
    shards = tmp_path / "shards"
    first = shards / "shard-run-0-0.npz"
    data = first.read_bytes()
    # The final game appeared after the learner stopped rescanning.
    last = shards / "shard-run-0-24.npz"
    last.rename(tmp_path / last.name)
    window = ReplayWindow(shards, TTT, capacity=6)
    window.rescan()
    assert not first.exists()
    first.write_bytes(data)  # committed eviction, interrupted unlink
    (tmp_path / last.name).rename(last)
    assert verify_acceptance(tmp_path, TTT, cfg, spike=True).passed
    assert first.exists()  # the verifier never sweeps the window
    first.unlink()
    assert verify_acceptance(tmp_path, TTT, cfg, spike=True).passed


def test_unreported_game_still_fails_when_the_extra_shard_has_been_evicted(tmp_path):
    cfg = make_run(tmp_path)
    shards = tmp_path / "shards"
    _write_game_shard(shards, "run", "0", 25, [0, 1, 0], 0)
    evicted = ReplayWindow(shards, TTT, capacity=3).rescan().evicted_shard_ids
    assert "shard-run-0-25.npz" in evicted
    report = verify_acceptance(tmp_path, TTT, cfg, spike=True)
    assert not report.passed
    assert "games=25.0 vs 26 ids, stored=75.0 vs 78 samples" in report.render()


def test_retains_actual_game_indices_and_versions_from_multi_game_shard(tmp_path):
    from core.acceptance import _scan_shards

    # A shard sequence is independent of the actor's reserved game indices.
    games = _game_records("r", "a-1", 91, [0, 1], 0) + _game_records("r", "a-1", 92, [1, 0, 1], 3)
    path = tmp_path / shard_filename("r", "a-1", 4)
    write_shard(path, TTT, games, run_id="r", actor_id="a-1", seq=4)
    before = _scan_shards(tmp_path, TTT, all_plies=False)
    ReplayWindow(tmp_path, TTT, capacity=2).rescan()
    assert not path.exists()
    assert before.games == {("r", "a-1", 91), ("r", "a-1", 92)}
    assert before.versions == {0, 3}
    assert _scan_shards(tmp_path, TTT, all_plies=False) == before


@pytest.mark.parametrize("failure", ["evidence", "mark"])
def test_failure_before_eviction_commit_preserves_payload_and_allows_retry(
    tmp_path, monkeypatch, failure
):
    import core.replay_window as replay

    cfg = make_run(tmp_path)
    shards = tmp_path / "shards"
    window = ReplayWindow(shards, TTT, capacity=72)
    publish = replay._atomic_write_json

    def interrupt(path, payload):
        if failure == "evidence" and path.parent.name == "evicted":
            raise OSError("interrupted write")
        if failure == "mark" and path == manifest_path(shards):
            if any(row["status"] == "evicted" for row in payload["shards"]):
                raise OSError("interrupted write")
        publish(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(replay, "_atomic_write_json", interrupt)
        with pytest.raises(OSError, match="interrupted write"):
            window.rescan()
    assert window.live_positions == 75
    assert len(list(shards.glob("shard-*.npz"))) == 25
    assert verify_acceptance(tmp_path, TTT, cfg, spike=True).passed
    assert len(window.rescan().evicted_shard_ids) == 1
    assert window.live_positions == 72
    assert verify_acceptance(tmp_path, TTT, cfg, spike=True).passed


@pytest.fixture
def retired(tmp_path):
    """Two retired shards and 23 live payloads. Actor counters still balance."""
    cfg = make_run(tmp_path)
    shards = tmp_path / "shards"
    removed = ReplayWindow(shards, TTT, capacity=69).rescan().evicted_shard_ids
    assert len(removed) == 2
    return cfg, shards, [shards / "evicted" / (name + ".json") for name in removed]


def _reject_damage(root, cfg):
    report = verify_acceptance(root, TTT, cfg, spike=True)
    assert not report.passed
    assert "[FAIL] shards readable" in report.render()


@pytest.mark.parametrize("damage", ["lost", "truncated", "swapped", "missing_live"])
def test_missing_or_misplaced_evidence_fails(tmp_path, retired, damage):
    cfg, shards, (first, second) = retired
    if damage == "lost":
        first.unlink()  # also covers a legacy eviction without a receipt
    elif damage == "truncated":
        first.write_text("{")
    elif damage == "swapped":
        first.write_bytes(second.read_bytes())
    else:
        next(shards.glob("shard-*.npz")).unlink()
    _reject_damage(tmp_path, cfg)


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda d: setitem(d["samples"][0], 0, 907), id="index"),
        pytest.param(lambda d: setitem(d["samples"][0], 1, 1), id="version"),
        pytest.param(lambda d: d["samples"].pop(), id="count"),
        pytest.param(lambda d: setitem(d["samples"][0], 2, 99), id="ply"),
        pytest.param(lambda d: d["samples"][0].pop(), id="missing-ply"),
        pytest.param(lambda d: d.update(schema_version=3), id="unknown-version"),
        pytest.param(lambda d: d.update(fingerprint="0" * 64), id="fingerprint"),
        pytest.param(lambda d: d.update(schema_version=True), id="boolean-version"),
        pytest.param(lambda d: d.update(seq=False), id="boolean-sequence"),
    ],
)
def test_corrupt_eviction_record_fails(tmp_path, retired, mutate):
    cfg, _, (receipt, _) = retired
    body = json.loads(receipt.read_bytes())
    mutate(body)
    receipt.write_text(json.dumps(body))
    _reject_damage(tmp_path, cfg)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"status": "live"}, id="live"),
        pytest.param({"status": "other"}, id="unknown"),
        pytest.param({"shard_id": "../shard-run-0-0.npz"}, id="unsafe-path"),
        pytest.param({"num_positions": 3.0}, id="float-count"),
    ],
)
def test_invalid_inventory_row_fails(tmp_path, retired, change):
    cfg, shards, _ = retired
    path = manifest_path(shards)
    inventory = json.loads(path.read_bytes())
    inventory["shards"][0].update(change)
    path.write_text(json.dumps(inventory))
    _reject_damage(tmp_path, cfg)


@pytest.mark.parametrize("damage", ["wrong_total", "duplicate", "boolean_version"])
def test_invalid_manifest_fails(tmp_path, retired, damage):
    cfg, shards, _ = retired
    path = manifest_path(shards)
    inventory = json.loads(path.read_bytes())
    if damage == "wrong_total":
        inventory["positions_stored_total"] += 1
    elif damage == "duplicate":
        duplicate = inventory["shards"][0]
        inventory["shards"].append(duplicate)
        inventory["positions_stored_total"] += duplicate["num_positions"]
    else:
        inventory["schema_version"] = True
    path.write_text(json.dumps(inventory))
    _reject_damage(tmp_path, cfg)


def test_production_cli_checks_earlier_versions_after_eviction(tmp_path, capsys):
    from dataclasses import replace

    from core.run_identity import load_launch_config
    from games.blokus_duo import BlokusDuo
    from tests.test_blokus_duo_config_file import CONFIG
    from tests.test_run_entrypoint import rs

    game = BlokusDuo()
    run = make_run(tmp_path, production=True, spike=False, game=game)
    launch = replace(load_launch_config(CONFIG), num_actors=1, run=run)
    (tmp_path / "config.json").write_text(json.dumps(launch.to_dict()))
    # Only version zero remains on disk in the last four (lexicographic) files.
    shards = tmp_path / "shards"
    ReplayWindow(shards, game, capacity=12).rescan()
    assert rs.main(["--verify-acceptance", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "model_version(s) played: [0, 1]" in out
    assert "verdict: PASS" in out
    next((shards / "evicted").glob("*.json")).unlink()
    assert rs.main(["--verify-acceptance", str(tmp_path)]) == 1
    assert "verdict: FAIL" in capsys.readouterr().out


def test_bad_payload_cannot_be_retired_as_valid_evidence(tmp_path):
    from core.replay_window import ReplayManifestError

    first = tmp_path / shard_filename("r", "0", 0)
    _write_game_shard(tmp_path, "r", "0", 0, [0, 1, 0], 0)
    w = ReplayWindow(tmp_path, TTT, capacity=3)
    w.rescan()
    first.write_bytes(b"corrupted after ingestion")
    _write_game_shard(tmp_path, "r", "0", 1, [1, 0, 1], 1)
    with pytest.raises((ValueError, ReplayManifestError)):
        w.rescan()
    assert first.exists()
    assert not (tmp_path / "evicted").exists()
    assert all(row.status == "live" for row in ReplayWindow(tmp_path, TTT).shard_entries)


@pytest.fixture
def pending_delete(tmp_path, monkeypatch):
    """A committed eviction whose payload survived a failed unlink."""
    from pathlib import Path

    cfg = make_run(tmp_path)
    shards = tmp_path / "shards"
    first = shards / "shard-run-0-0.npz"
    unlink = Path.unlink

    def interrupt(path, *args, **kwargs):
        if path == first:
            raise OSError("interrupted unlink")
        unlink(path, *args, **kwargs)

    window = ReplayWindow(shards, TTT, capacity=72)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupt)
        with pytest.raises(OSError, match="interrupted unlink"):
            window.rescan()
    assert first.is_file()
    assert window.live_positions == 72
    receipt = shards / "evicted" / (first.name + ".json")
    return cfg, first, receipt


def test_restart_preserves_evidence_for_a_legacy_pending_unlink(tmp_path, pending_delete):
    cfg, first, receipt = pending_delete
    expected = receipt.read_bytes()
    receipt.unlink()  # old manifest marked the shard without writing evidence
    assert verify_acceptance(tmp_path, TTT, cfg, spike=True).passed
    assert not receipt.exists()
    restored = ReplayWindow(first.parent, TTT, capacity=72)
    before = manifest_path(first.parent).read_bytes()
    restored.rescan()
    assert not first.exists()
    assert receipt.read_bytes() == expected
    assert manifest_path(first.parent).read_bytes() == before
    assert restored.live_positions == 72 and restored.positions_stored == 75
    assert verify_acceptance(tmp_path, TTT, cfg, spike=True).passed


def test_retry_preserves_payload_when_legacy_receipt_cannot_be_written(pending_delete, monkeypatch):
    import core.replay_window as replay

    _, first, receipt = pending_delete
    held = first.read_bytes()
    receipt.unlink()

    def fail_write(path, payload):
        assert path == receipt
        raise OSError("no space")

    window = ReplayWindow(first.parent, TTT, capacity=72)
    with monkeypatch.context() as patch:
        patch.setattr(replay, "_atomic_write_json", fail_write)
        with pytest.raises(OSError, match="no space"):
            window.rescan()
    assert first.read_bytes() == held
    window.rescan()
    assert not first.exists() and receipt.exists()


def test_retry_keeps_recoverable_payload_if_existing_evidence_is_damaged(pending_delete):
    from core.replay_window import ReplayManifestError

    _, first, receipt = pending_delete
    held = first.read_bytes()
    damaged = json.loads(receipt.read_bytes())
    damaged["samples"][0][1] += 1
    receipt.write_text(json.dumps(damaged))
    with pytest.raises(ReplayManifestError, match="inconsistent eviction evidence"):
        ReplayWindow(first.parent, TTT, capacity=72).rescan()
    assert first.read_bytes() == held
    assert json.loads(receipt.read_bytes()) == damaged


def _replace_game(shards, index, versions, plies=(0, 1, 3)):
    from dataclasses import replace

    rows = _game_records("run", "0", index, [0, 1, 1], 0, TTT, plies=plies)
    records = [replace(row, model_version=v) for row, v in zip(rows, versions, strict=True)]
    path = shards / shard_filename("run", "0", index)
    path.unlink()
    write_shard(path, TTT, records, run_id="run", actor_id="0", seq=index)


@pytest.mark.parametrize("spike", [False, True])
@pytest.mark.parametrize(
    "versions,plies,reason",
    [
        ((0, 1, 0), (0, 1, 3), "changed model_version"),
        ((77,) * 3, (0, 1, 3), "unpublished"),
        ((0,) * 3, (0, 1, 1), "duplicate stored ply"),
        ((0,) * 3, (0, 2, 3), "missing full-budget opening"),
        ((0,) * 3, (0, 1, 6), "outside the played game"),
    ],
)
def test_m5_per_game_identities_survive_eviction(tmp_path, spike, versions, plies, reason):
    cfg = make_run(tmp_path, production=not spike, spike=spike)
    shards = tmp_path / "shards"
    _replace_game(shards, 0, versions, plies)
    for retired in (False, True):
        if retired:
            ReplayWindow(shards, TTT, capacity=12).rescan()
            assert not (shards / shard_filename("run", "0", 0)).exists()
        report = verify_acceptance(tmp_path, TTT, cfg, spike=spike)
        assert not report.passed and reason in report.render(), report.render()


def test_a_single_sample_is_not_a_successful_model_reload(tmp_path):
    cfg = make_run(tmp_path, production=True, spike=False)
    shards = tmp_path / "shards"
    for index in range(11, 25):
        _replace_game(shards, index, [0] * 3)
    assert not verify_acceptance(tmp_path, TTT, cfg).passed
    _replace_game(shards, 0, [0, 1, 0])
    assert not verify_acceptance(tmp_path, TTT, cfg).passed
    _replace_game(shards, 0, [1, 1, 1])
    assert verify_acceptance(tmp_path, TTT, cfg).passed


def test_a_negative_ply_cannot_be_accepted_or_retired(tmp_path):
    from core.replay_window import ReplayManifestError

    cfg = make_run(tmp_path)
    shards = tmp_path / "shards"
    _replace_game(shards, 0, [0] * 3, [-1, 1, 3])
    report = verify_acceptance(tmp_path, TTT, cfg, spike=True)
    assert not report.passed and "outside the played game" in report.render(), report.render()
    with pytest.raises(ReplayManifestError, match="invalid sample identity"):
        ReplayWindow(shards, TTT, capacity=12).rescan()
    assert (shards / shard_filename("run", "0", 0)).exists()


def _as_version_one(receipt, *, change=False):
    """Recreate the old on-disk format, independent of the new writer."""
    import hashlib

    data = json.loads(receipt.read_bytes())
    del data["sha256"]
    data["schema_version"] = 1
    data["samples"] = [row[:2] for row in data["samples"]]
    if change:
        data["samples"][1][1] = 1
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    receipt.write_text(json.dumps(data | {"sha256": hashlib.sha256(raw).hexdigest()}))


def test_legacy_eviction_keeps_only_the_proof_it_has(tmp_path):
    cfg = make_run(tmp_path)
    shards = tmp_path / "shards"
    ReplayWindow(shards, TTT, capacity=12).rescan()
    receipt = shards / "evicted/shard-run-0-0.npz.json"
    _as_version_one(receipt)
    original = receipt.read_bytes()
    report = verify_acceptance(tmp_path, TTT, cfg, spike=True)
    assert report.passed and "3 legacy samples without ply numbers" in report.render()
    assert receipt.read_bytes() == original
    _as_version_one(receipt, change=True)
    report = verify_acceptance(tmp_path, TTT, cfg, spike=True)
    assert not report.passed and "changed model_version" in report.render()


def test_pending_legacy_unlink_keeps_the_ply_evidence(pending_delete):
    cfg, first, receipt = pending_delete
    _as_version_one(receipt)
    ReplayWindow(first.parent, TTT, capacity=72).rescan()
    saved = json.loads(receipt.read_bytes())
    assert not first.exists() and saved["schema_version"] == 2
    assert saved["samples"] == [[0, 0, 0], [0, 0, 1], [0, 0, 3]]
    report = verify_acceptance(first.parent.parent, TTT, cfg, spike=True)
    assert report.passed and "legacy" not in report.render()


def test_conflicting_legacy_receipt_cannot_delete_the_payload(pending_delete):
    from core.replay_window import ReplayManifestError

    _, first, receipt = pending_delete
    _as_version_one(receipt, change=True)
    original = first.read_bytes(), receipt.read_bytes()
    with pytest.raises(ReplayManifestError, match="differs from payload"):
        ReplayWindow(first.parent, TTT, capacity=72).rescan()
    assert (first.read_bytes(), receipt.read_bytes()) == original
