"""Publish-time liveness is indexed by member version, including after a restart."""

import json
import math

import pytest

from core import eval_run
from core.metrics import EpochMetricsWriter
from core.observability import CHECKPOINT_PUBLISHED_KIND
from tests.test_eval_orchestrator import _build_watched_run, _write_scored_member


def marker(version, timestamp):
    return {"kind": CHECKPOINT_PUBLISHED_KIND, "model_version": version, "timestamp": timestamp}


def test_missing_publish_between_high_lags_is_unknown_until_the_event_arrives(tmp_path):
    _build_watched_run(tmp_path, k_total=7)
    learner = EpochMetricsWriter(tmp_path, "learner")
    for v in (1, 2, 3, 4, 5, 7):
        learner.append(marker(v, v * 3600))
    report = eval_run.build_liveness_report(tmp_path)
    assert [s["lag"] for s in report["lag_samples"]] == [1, 2, 3, 4, 5, 7]
    assert report["lag_breached"] is None
    assert report["lag_samples_complete"] is False
    assert report["lag_bound_met"] is None
    assert [i["to_version"] for i in report["interval_throughput"]] == [2, 3, 4, 5]
    assert eval_run._publish_cadence_hours(tmp_path, 7) is None

    # A marker recovered later must fill exactly one hole in the append-only file.
    history = tmp_path / "eval" / "liveness.jsonl"
    before = history.read_bytes()
    learner.append(marker(6, 6 * 3600))
    caught = eval_run.build_liveness_report(tmp_path)
    assert history.read_bytes().startswith(before)
    assert caught["samples"] == 7
    assert caught["lag_breached"] is True
    assert caught["lag_samples_complete"] is True
    assert caught["lag_bound_met"] is False
    assert [i["to_version"] for i in caught["interval_throughput"]] == list(range(2, 8))
    assert eval_run._publish_cadence_hours(tmp_path, 7) == pytest.approx(1)


def test_adjacent_excesses_still_breach_before_all_markers_arrive(tmp_path):
    _build_watched_run(tmp_path, k_total=8)
    learner = EpochMetricsWriter(tmp_path, "learner")
    for v in (1, 5, 6):
        learner.append(marker(v, v * 60))
    report = eval_run.build_liveness_report(tmp_path)
    assert report["lag_breached"] is True
    assert report["lag_bound_met"] is None
    assert report["lag_samples_complete"] is False
    assert [(r["from_version"], r["to_version"]) for r in report["interval_throughput"]] == [(5, 6)]


@pytest.mark.parametrize("present", [(1, 3), (2, 3), (1, 2)])
def test_missing_first_middle_or_latest_event_cannot_inflate_sizing(tmp_path, present):
    _build_watched_run(tmp_path, k_total=3)
    learner = EpochMetricsWriter(tmp_path, "learner")
    for v in present:
        learner.append(marker(v, v * 3600))
    assert eval_run._publish_cadence_hours(tmp_path, 3) is None


@pytest.mark.parametrize("bad", [True, 1.0, 1.5])
def test_malformed_member_id_does_not_stand_in_for_a_real_publish(tmp_path, bad):
    _build_watched_run(tmp_path, k_total=2)
    learner = EpochMetricsWriter(tmp_path, "learner")
    learner.append(marker(bad, 10))
    learner.append(marker(2, 20))
    assert eval_run._publish_timestamps(tmp_path, 2) == {2: 20}
    assert eval_run._publish_cadence_hours(tmp_path, 2) is None


@pytest.mark.parametrize("bad", [True, math.nan, math.inf, "bad", None])
def test_invalid_marker_can_be_recovered_without_restart(tmp_path, bad):
    _build_watched_run(tmp_path, k_total=2)
    learner = EpochMetricsWriter(tmp_path, "learner")
    learner.append(marker(1, bad))
    learner.append(marker(2, 20))
    tail = eval_run._MetricsTail(tmp_path, 2)
    assert tail.poll().publish_timestamps() == {2: 20}
    learner.append(marker(1, 10))
    assert tail.poll().publish_timestamps() == {1: 10, 2: 20}


@pytest.mark.parametrize("change", ["duplicate", "lost_marker", "timestamp", "lag", "changed_lag"])
def test_saved_lag_without_the_original_event_cannot_certify_a_pass(tmp_path, change):
    _build_watched_run(tmp_path, k_total=1)
    learner = EpochMetricsWriter(tmp_path, "learner")
    learner.append(marker(1, 10))
    _write_scored_member(tmp_path, 1, [1.0])
    original = eval_run.build_liveness_report(tmp_path)
    assert original["lag_bound_met"] is True
    log = tmp_path / "eval" / "liveness.jsonl"
    sample = json.loads(log.read_bytes())
    if change == "duplicate":
        log.write_bytes(log.read_bytes() * 2)
    elif change == "lost_marker":
        next((tmp_path / "metrics").glob("learner-*.jsonl")).unlink()
    else:
        if change == "changed_lag":
            assert sample["lag"] == 1
            sample["lag"] = 0
        else:
            sample[change] = -1
        log.write_text(json.dumps(sample) + "\n")
    raw = log.read_bytes()
    report = eval_run.build_liveness_report(tmp_path)
    assert not report["lag_samples_complete"]
    assert report["lag_breached"] is None
    assert report["lag_bound_met"] is None
    assert report["caught_up"] is True
    assert log.read_bytes() == raw


def test_one_high_observation_written_twice_is_not_a_streak(tmp_path):
    _build_watched_run(tmp_path, k_total=5)
    learner = EpochMetricsWriter(tmp_path, "learner")
    for version in range(1, 6):
        learner.append(marker(version, version * 100))
    assert eval_run.build_liveness_report(tmp_path)["lag_breached"] is False
    path = tmp_path / "eval" / "liveness.jsonl"
    rows = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(rows + rows[-1:]))
    report = eval_run.build_liveness_report(tmp_path)
    assert report["lag_breached"] is None
    assert report["lag_bound_met"] is None
