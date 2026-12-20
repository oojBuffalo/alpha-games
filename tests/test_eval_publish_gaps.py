"""Publish-time liveness is indexed by member version, including after a restart."""

import json
import math

import pytest

from core import eval_run
from core.eval_store import ManifestError, manifest_path
from core.metrics import EpochMetricsWriter
from core.observability import CHECKPOINT_PUBLISHED_KIND, reduce_run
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


def test_ambiguous_publication_cannot_satisfy_cadence_or_hide_a_breach(tmp_path):
    _build_watched_run(tmp_path, k_total=6)
    learner = EpochMetricsWriter(tmp_path, "learner")
    for version in range(1, 6):
        learner.append(dict(marker(version, version * 10), learner_step=version * 200))
    for version in range(1, 7):
        _write_scored_member(tmp_path, version, [1.0])
    # The real publish happened before scoring. Taking the last timestamp
    # instead would make the sixth member look caught up at publication.
    path = next((tmp_path / "metrics").glob("learner-*.jsonl"))
    ambiguous = json.dumps(dict(marker(6, 60), learner_step=1200))[:-1]
    with path.open("a") as stream:
        stream.write(ambiguous + ', "timestamp": 9999999999}\n')

    partial = eval_run.build_liveness_report(tmp_path)
    assert partial["lag_bound_met"] is None
    assert partial["samples"] == 5
    assert eval_run._publish_cadence_hours(tmp_path, 6) is None
    with pytest.raises(ValueError, match="duplicate field 'timestamp'"):
        reduce_run(tmp_path)

    # Live recovery can pick up the next unambiguous record without
    # treating the invalid line as an extra member.
    learner.append(dict(marker(6, 60), learner_step=1200))
    full = eval_run.build_liveness_report(tmp_path)
    assert full["lag_samples_complete"] and full["lag_breached"]
    assert full["lag_bound_met"] is False
    assert eval_run._publish_cadence_hours(tmp_path, 6) == pytest.approx(10 / 3600)


@pytest.mark.parametrize("proc", ["actor-0", "orchestrator", "learner-copy"])
def test_publications_must_come_from_the_learner(tmp_path, proc):
    _build_watched_run(tmp_path, k_total=2)
    learner = EpochMetricsWriter(tmp_path, "learner")
    learner.append(dict(marker(1, 10), learner_step=200))
    EpochMetricsWriter(tmp_path, proc).append(dict(marker(2, 20), learner_step=400))
    tail = eval_run._MetricsTail(tmp_path, 2)
    assert tail.poll().publish_timestamps() == {1: 10}
    assert eval_run._publish_cadence_hours(tmp_path, 2) is None
    assert eval_run.build_liveness_report(tmp_path)["lag_bound_met"] is None
    with pytest.raises(ValueError, match="learner"):
        reduce_run(tmp_path)
    learner.append(marker(2, 30))
    assert tail.poll().publish_timestamps() == {1: 10, 2: 30}


def test_duplicate_inside_a_metrics_group_invalidates_the_whole_write(tmp_path):
    _build_watched_run(tmp_path, k_total=2)
    path = tmp_path / "metrics" / "learner-0.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        "["
        + json.dumps(marker(1, 10))
        + ', {"extra":{"v":1,"\\u0076":2}}]\n'
        + json.dumps(marker(2, 20))
        + "\n"
    )
    tail = eval_run._MetricsTail(tmp_path, 2)
    assert tail.poll().publish_timestamps() == {2: 20}
    with path.open("a") as stream:
        stream.write(json.dumps([marker(1, 10)]) + "\n")
    assert tail.poll().publish_timestamps() == {1: 10, 2: 20}


@pytest.mark.parametrize(
    "broken",
    [
        b"{bad}",
        b"[]",
        b"{}",
        b"\xff",
        b'{"published_version":"1"}',
        b'{"published_version":false}',
        b'{"published_version":1,"lag":0,"timestamp":NaN}',
        b'{"published_version":1,"lag":0,"timestamp":1e900}',
        b'{"published_version":1,"lag":0,"timestamp":' + b"9" * 500 + b"}",
        b'{"published_version":1,"lag":0,"lag":1,"timestamp":10,"source":"publish_marker"}',
    ],
)
def test_unreadable_history_preserves_the_log_and_cannot_certify_a_pass(tmp_path, broken):
    _build_watched_run(tmp_path, k_total=2)
    learner = EpochMetricsWriter(tmp_path, "learner")
    for version in (1, 2):
        learner.append(marker(version, version * 10))
        _write_scored_member(tmp_path, version, [1.0])
    initial = eval_run.build_liveness_report(tmp_path)
    assert initial["lag_bound_met"] is True
    assert initial.get("invalid_lag_samples", 0) == 0
    history = tmp_path / "eval" / "liveness.jsonl"
    history.write_bytes(broken + b"\n" + history.read_bytes().splitlines(keepends=True)[1])
    damaged = history.read_bytes()
    saved = tmp_path / "eval" / "liveness.json"
    original = saved.read_bytes()
    with eval_run._writer_lock(tmp_path):
        view = eval_run.build_liveness_report(tmp_path)
        assert view["invalid_lag_samples"] == 1 and view["lag_bound_met"] is None
        assert saved.read_bytes() == original and history.read_bytes() == damaged

    current = eval_run.build_liveness_report(tmp_path)
    assert current["invalid_lag_samples"] == 1 and current["samples"] == 2
    assert current["lag_samples_complete"] is False
    assert current["lag_bound_met"] is None and current["lag_breached"] is None
    assert current["caught_up"] and json.loads(saved.read_bytes()) == current
    assert history.read_bytes().startswith(damaged)
    once = history.read_bytes()
    assert eval_run.build_liveness_report(tmp_path) == current
    assert history.read_bytes() == once


def test_damaged_sample_does_not_hide_two_other_adjacent_excesses(tmp_path):
    _build_watched_run(tmp_path, k_total=6)
    learner = EpochMetricsWriter(tmp_path, "learner")
    for version in range(1, 6):
        learner.append(marker(version, version * 10))
    eval_run.build_liveness_report(tmp_path)
    history = tmp_path / "eval" / "liveness.jsonl"
    with history.open("ab") as stream:
        stream.write(b"null\n")
    learner.append(marker(6, 60))
    report = eval_run.build_liveness_report(tmp_path)
    assert report["lag_breached"] is True
    assert report["lag_bound_met"] is None
    assert report["invalid_lag_samples"] == 1
    assert [s["lag"] for s in report["lag_samples"]] == [1, 2, 3, 4, 5, 6]


def _intervals(root, *, steps=(0, 200, 400), times=(10, 20, 30), game=None):
    _build_watched_run(root, k_total=3)
    learner = EpochMetricsWriter(root, "learner")
    for i, (stamp, step) in enumerate(zip(times, steps, strict=True), 1):
        learner.append(dict(marker(i, stamp), learner_step=step))
    if game is not None:
        actor = EpochMetricsWriter(root, "actor-0")
        actor.append_many(
            [
                {"kind": "delta", "series": "games_completed", "timestamp": 25, "value": 1.0},
                {"kind": "delta", "series": "games_completed", **game},
            ]
        )
    report = eval_run.build_liveness_report(root)
    assert report["lag_samples_complete"] and report["lag_breached"] is False
    json.dumps(report, allow_nan=False)
    return report["interval_throughput"]


@pytest.mark.parametrize("bad", [True, -1, 0.5, "1", None, math.inf, math.nan, 10**500])
def test_bad_game_count_does_not_block_lag_or_other_intervals(tmp_path, bad):
    first, second = _intervals(tmp_path, game={"timestamp": 20, "value": bad})
    assert first["games_per_hour"] is None
    assert second["games_per_hour"] == 360
    assert first["learner_steps_per_sec"] == second["learner_steps_per_sec"] == 20


@pytest.mark.parametrize("bad", [False, "15", None, math.inf, 10**500])
def test_unplaceable_game_cannot_give_a_false_zero_rate(tmp_path, bad):
    rows = _intervals(tmp_path, game={"timestamp": bad, "value": 1})
    assert all(row["games_per_hour"] is None for row in rows)
    assert all(row["learner_steps_per_sec"] == 20 for row in rows)


@pytest.mark.parametrize("bad", [True, -1, 1.5, "200", 10**500])
def test_unusable_step_count_does_not_hide_game_progress(tmp_path, bad):
    rows = _intervals(tmp_path, steps=(bad, 200, 400), game={"timestamp": 15, "value": 2})
    assert rows[0]["learner_steps_per_sec"] is None
    assert rows[1]["learner_steps_per_sec"] == 20
    assert [r["games_per_hour"] for r in rows] == [720, 360]


def test_finite_markers_with_unrepresentable_duration_or_rate(tmp_path):
    wide, _ = _intervals(tmp_path / "wide", times=(-1e308, 1e308, 1e308))
    assert wide["interval_seconds"] is None
    assert wide["games_per_hour"] is wide["learner_steps_per_sec"] is None
    narrow, _ = _intervals(tmp_path / "small", times=(0.0, 1e-320, 1.0))
    assert narrow["interval_seconds"] == 1e-320
    assert narrow["learner_steps_per_sec"] is None


def test_missing_count_and_backward_step_only_remove_the_affected_rates(tmp_path):
    left, right = _intervals(tmp_path, steps=(201, 200, 200), game={"timestamp": 15})
    assert left["games_per_hour"] is left["learner_steps_per_sec"] is None
    assert right["games_per_hour"] == 360
    assert right["learner_steps_per_sec"] == 0


def test_damaged_actor_group_cannot_hide_games_or_break_another_poll(tmp_path):
    _intervals(tmp_path, game={"timestamp": 15, "value": 2.0})
    tail = eval_run._MetricsTail(tmp_path, 3)
    assert [r["games_per_hour"] for r in tail.poll().interval_series()] == [720, 360]
    (actor,) = (tmp_path / "metrics").glob("actor-0-*.jsonl")
    with actor.open("a") as stream:
        stream.write('[{"kind":"delta","series":"games_completed","timestamp":15,"value":1')
    assert [r["games_per_hour"] for r in tail.poll().interval_series()] == [720, 360]
    with actor.open("a") as stream:
        stream.write(',"value":2}]\n')
    rows = tail.poll().interval_series()
    assert all(row["games_per_hour"] is None for row in rows)
    assert all(row["learner_steps_per_sec"] == 20 for row in rows)
    assert tail.poll().interval_series() == rows


@pytest.mark.parametrize("times", [(-1e308, 0, 1e308), (-(10**308), 10**308, 10**308)])
def test_unrepresentable_publication_gaps_cannot_size_a_run(tmp_path, times):
    _intervals(tmp_path, times=times)
    assert eval_run._publish_cadence_hours(tmp_path, 3) is None


@pytest.mark.parametrize("key", ["completed_at", r"completed_\u0061t"])
def test_second_completion_time_cannot_erase_a_lag_breach(tmp_path, key):
    _build_watched_run(tmp_path, k_total=6)
    writer = EpochMetricsWriter(tmp_path, "learner")
    for version in range(1, 7):
        writer.append(marker(version, version * 10))
        _write_scored_member(tmp_path, version, [1.0])
    # All scoring finished after the sixth publish. Counting even the first
    # member as complete at the start would turn lags 5, 6 into 4, 5.
    path = manifest_path(tmp_path)
    original = path.read_bytes()
    data = json.loads(original)
    cell = data["members"]["1"]["required_cells"][0]
    completed = data["cells"][cell]["completed_at"]
    field = f'"completed_at": {completed}'
    raw = json.dumps(data).replace(field, field + f', "{key}": 5', 1)
    path.write_text(raw)
    with pytest.raises(ManifestError, match="duplicate field 'completed_at'"):
        eval_run.build_liveness_report(tmp_path)
    assert path.read_text() == raw
    assert not (tmp_path / "eval" / "liveness.json").exists()
    assert not (tmp_path / "eval" / "liveness.jsonl").exists()
    path.write_bytes(original)
    restored = eval_run.build_liveness_report(tmp_path)
    assert restored["lag_samples_complete"] and restored["lag_breached"]
    assert restored["lag_bound_met"] is False
