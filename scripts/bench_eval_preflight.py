"""Measure M5.5 training with evaluation idle then active. See docs/bench/m5_5-runbook.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import sys
from bisect import bisect_left, bisect_right
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import monotonic, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.acceptance import check_spike_stop, fresh_run_id  # noqa: E402
from core.checkpoint import (  # noqa: E402
    published_checkpoint_path,
    resume_path,
    select_resume_bundle,
)
from core.eval_run import (  # noqa: E402
    EvalExecution,
    checkpoint_dir,
    compare_liveness_throughput,
    current_cpu_ids,
    load_eval_config,
    schedulable_versions,
    validate_cpu_ids,
)
from core.metrics import (  # noqa: E402
    epoch_metrics_path,
    iter_epoch_records,
    metrics_dir,
    next_epoch,
    parse_metrics_line,
)
from core.observability import reduce_run  # noqa: E402
from core.replay_shard import _atomic_write_json  # noqa: E402
from core.replay_window import STATUS_LIVE, ReplayWindow, manifest_path  # noqa: E402
from core.run_identity import (  # noqa: E402
    CONFIG_FILENAME,
    RUN_RECORD_FILENAME,
    compute_config_hash,
    compute_document_hash,
    load_launch_config,
    read_run_record,
    read_stored_config_document,
)
from games.registry import build_game_factory  # noqa: E402
from scripts.bench_leaf_batch import CONFIG, require_gpu, validate_hardware  # noqa: E402
from scripts.run_eval import cmd_bench  # noqa: E402
from scripts.run_selfplay import cmd_resume  # noqa: E402


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(root: Path) -> str:
    """Cover every copied byte, including optimizer state, replay shards and metrics."""
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"snapshot contains a symlink: {path}")
        if not path.is_dir():
            if not path.is_file():
                raise ValueError(f"unexpected snapshot entry: {path}")
            entries.append((str(path.relative_to(root)), sha(path)))
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def records(stream):
    """Retain the start offset of any incomplete actor flush until its newline arrives."""
    while line := stream.readline():
        if not line.endswith(b"\n"):
            stream.seek(-len(line), 1)
            break
        yield from parse_metrics_line(line)


def series(path: Path, name: str) -> list[dict]:
    with path.open("rb") as stream:
        return [r for r in records(stream) if r.get("series") == name]


def observe(actors, learner, base, warmup, count, done):
    """Take readings as the two complete game records arrive, before offline reduction."""
    boundaries = {warmup: "start", warmup + count: "end"}
    marks = {}
    seen = 0
    streams = {}
    finished = False
    with ExitStack() as stack:
        while True:
            completed = []
            for path in actors:
                if path not in streams:
                    if not path.exists():
                        continue
                    streams[path] = stack.enter_context(path.open("rb"))
                for record in records(streams[path]):
                    if record.get("series") != "games_completed":
                        continue
                    if record["value"] != 1:
                        raise ValueError("each actor flush must represent one game")
                    completed.append(record["timestamp"])
            # Several actors can finish inside one poll. Directory order is not game order.
            for stamp in sorted(completed):
                seen += 1
                if seen not in boundaries:
                    continue
                label = boundaries[seen]
                marks[label + "_monotonic"] = monotonic()
                marks[label + "_actor_timestamp"] = stamp
                marks[label + "_detection_seconds"] = time() - stamp
                marks[label + "_completed_games"] = base + seen
                steps = series(learner, "learner_step") if learner.exists() else []
                step = step_at(steps, stamp)
                if step is None:
                    raise ValueError("no resumed learner counter at the boundary")
                marks[label + "_learner_steps"] = step
                if label == "end":
                    return marks
            if finished:
                raise ValueError("incomplete monotonic measurement window")
            # One last read covers records flushed between the last poll and shutdown.
            finished = done.wait(0.005)


def step_at(steps, stamp):
    """Exclude learner updates made while detecting or reading a game boundary."""
    return max((r["value"] for r in steps if r["timestamp"] <= stamp), default=None)


def _event_time(row, label):
    stamp = row.get("timestamp")
    if type(stamp) not in (int, float) or not math.isfinite(stamp):
        raise ValueError(f"{label} needs a finite numeric timestamp, repeat both arms")
    return stamp


def _ordered_series(path, name, unit, first):
    """Check each writer before merging. Sorting hides backwards clock steps."""
    rows = series(path, name)
    before = None
    kind = "delta" if name == "games_completed" else "total"
    for ordinal, row in enumerate(rows, first):
        label = f"{path.name} {unit} {ordinal}"
        stamp = _event_time(row, label)
        value = row.get("value")
        if row.get("kind") != kind or type(value) not in (int, float):
            raise ValueError(f"{label} needs a numeric {kind}, repeat both arms")
        if kind == "delta" and value != 1:
            raise ValueError(f"{label} must count one completion, repeat both arms")
        if before is not None and stamp < before:
            raise ValueError(
                f"{label} has timestamp {stamp} before the previous {unit} at {before}, "
                "repeat both arms"
            )
        before = stamp
    return rows


def reconcile(actors, learner, warmup, count, marks, snapshot, segment):
    """Match both observed boundaries to a continuous, cleanly stopped resume."""
    base = snapshot["restored_games"]
    target = base + warmup + count
    if [s["kind"] for s in segment] != ["segment_start", "spike_stop", "segment_end"]:
        raise ValueError("unexpected training segment")
    start, stop, end = segment
    for marker in segment:
        _event_time(marker, marker["kind"])
    games = sorted(
        r["timestamp"] for p in actors for r in _ordered_series(p, "games_completed", "game", 1)
    )
    steps = _ordered_series(learner, "learner_step", "step", snapshot["restored_steps"] + 1)
    if (
        type(stop.get("target")) is not int
        or type(stop.get("games_completed")) is not int
        or stop["target"] != target
        or not target <= stop["games_completed"] <= base + len(games)
        or not start["timestamp"] <= stop["timestamp"] <= end["timestamp"]
    ):
        raise ValueError("unverified bounded stop")
    for ordinal, stamp in enumerate(games, 1):
        if not start["timestamp"] <= stamp <= end["timestamp"]:
            raise ValueError(
                f"resumed game {ordinal} has timestamp {stamp} outside the training "
                f"segment [{start['timestamp']}, {end['timestamp']}], repeat both arms"
            )
    # More games can finish during shutdown. Only count those already
    # possible when the orchestrator signalled the stop, including ties.
    possible = base + bisect_right(games, stop["timestamp"])
    if stop["games_completed"] > possible:
        raise ValueError(
            f"reported {stop['games_completed']} games but at most {possible} were "
            "complete at the stop, repeat both arms"
        )
    if not steps:
        raise ValueError("learner did not continue from the restored step")
    for expected, row in enumerate(steps, snapshot["restored_steps"] + 1):
        if row["value"] != expected:
            raise ValueError(
                "learner did not continue from the restored step "
                f"(expected {expected}, found {row['value']})"
            )
        stamp = row["timestamp"]
        if not start["timestamp"] <= stamp <= end["timestamp"]:
            raise ValueError(
                f"learner step {expected} has timestamp {stamp} outside the training "
                f"segment [{start['timestamp']}, {end['timestamp']}], repeat both arms"
            )
    for label, ordinal in (("start", warmup), ("end", warmup + count)):
        stamp = marks[label + "_actor_timestamp"]
        step = step_at(steps, stamp)
        completed = marks[label + "_completed_games"]
        observed_step = marks[label + "_learner_steps"]
        delay = marks[label + "_detection_seconds"]
        errors = []
        if games[ordinal - 1] != stamp:
            first = bisect_left(games, stamp) + 1
            last = bisect_right(games, stamp)
            if first > last:
                match = f"timestamp {stamp} is absent from the actor logs"
            elif first == last:
                match = f"timestamp {stamp} matches resumed game {first}"
            else:
                match = f"timestamp {stamp} matches resumed games {first}–{last}"
            errors.append(f"{match}, expected game {ordinal} at {games[ordinal - 1]}")
        if completed != base + ordinal:
            errors.append(f"completed games {completed}, expected {base + ordinal}")
        if step != observed_step:
            errors.append(f"learner step {observed_step}, expected {step} at {stamp}")
        if not 0 <= delay < 0.1:
            errors.append(f"detection delay {delay} seconds outside [0, 0.1)")
        if errors:
            detail = " and ".join(errors)
            raise ValueError(f"unverified {label} boundary ({detail}), repeat the full pair")
    if (
        marks["end_monotonic"] <= marks["start_monotonic"]
        or marks["end_learner_steps"] <= marks["start_learner_steps"]
    ):
        raise ValueError("need positive elapsed time and learner progress")


def train(root, cfg, snapshot):
    """Resume a private copy and observe only the newly opened process epochs."""
    t = cfg.run.throughput
    base = snapshot["restored_games"]

    def path(proc):
        return epoch_metrics_path(root, proc, next_epoch(root, proc))

    actors = [path(f"actor-{i}") for i in range(cfg.num_actors)]
    learner, driver = path("learner"), path("orchestrator")
    done = Event()
    target = base + t.warmup_games + t.measure_games
    with ThreadPoolExecutor(max_workers=1) as pool:
        reader = pool.submit(observe, actors, learner, base, t.warmup_games, t.measure_games, done)
        try:
            launched = cmd_resume(root / CONFIG_FILENAME, root, spike_games=target)
        finally:
            done.set()
        if not launched.spike_completed:
            raise ValueError("training did not reach a clean bounded stop")
        marks = reader.result()
    _atomic_write_json(root.parent / "observed.json", marks)
    with driver.open("rb") as stream:
        segment = list(records(stream))
    try:
        reconcile(actors, learner, t.warmup_games, t.measure_games, marks, snapshot, segment)
    except ValueError as exc:
        raise ValueError(f"{root.parent.name} failed reconciliation. {exc}") from exc
    start = segment[0]
    validate_hardware(start)
    for file, name in [(learner, "learner_amp_active"), *((p, "actor_amp_active") for p in actors)]:
        observations = series(file, name)
        if not observations or any(r["value"] != 1 for r in observations):
            raise ValueError(f"missing active AMP in {file}")
    marks["hardware_identity"] = {k: v for k, v in start.items() if k not in ("kind", "timestamp")}
    return marks


def identify_seed(seed):
    """Verify the exact launch profile and a usable training state before any resume."""
    digest = fingerprint(seed)
    raw, cfg = read_stored_config_document(seed)
    config_hash = compute_document_hash(raw)
    if (
        config_hash != compute_config_hash(load_launch_config(CONFIG))
        or not cfg.run.throughput.warmup_games
    ):
        raise ValueError("expected a seed from the current full M5 profile")
    totals = reduce_run(seed).totals
    base = int(totals["games_completed"])
    stop = check_spike_stop(seed, base)
    if not stop.passed:
        raise ValueError(f"seed must be a clean, fresh bounded spike ({stop.detail})")
    validate_hardware(next(iter_epoch_records(seed, "orchestrator")))
    game = build_game_factory(cfg.run)()
    bundle = select_resume_bundle(checkpoint_dir(seed), game)
    if (
        bundle is None
        or bundle.artifact_kind != "resume"
        or not bundle.learner_step
        or bundle.learner_step != totals["learner_step"]
        or not bundle.optimizer_state_dict.get("state")
        or not bundle.scaler_state_dict
    ):
        raise ValueError("seed needs learner, optimizer and AMP resume state")
    shards = seed / "shards"
    replay = ReplayWindow(shards, game)
    if replay.live_positions <= 0 or any(
        not (shards / e.shard_id).is_file() for e in replay.shard_entries if e.status == STATUS_LIVE
    ):
        raise ValueError("seed needs a complete live replay window")
    snapshot = {
        "run": fresh_run_id(seed),
        "restored_games": base,
        "restored_steps": bundle.learner_step,
        "sha256": digest,
        "resume_sha256": sha(resume_path(checkpoint_dir(seed))),
        "replay_sha256": sha(manifest_path(shards)),
    }
    return cfg, config_hash, snapshot


def identify_reference(reference, cfg):
    """Include every eligible opponent, the run identity and the publish cadence inputs."""
    raw, watched = read_stored_config_document(reference)
    if (watched.run.game, watched.run.game_config) != (cfg.run.game, cfg.run.game_config):
        raise ValueError("reference must use the same game and board as training")
    versions = schedulable_versions(reference, watched.run.training.checkpoint_count)
    if not versions:
        raise ValueError("reference needs a published member")
    members = {
        str(v): sha(published_checkpoint_path(checkpoint_dir(reference), v)) for v in versions
    }
    return {
        "run": read_run_record(reference).run_id,
        "member": versions[-1],
        "sha256": members[str(versions[-1])],
        "members": members,
        "config_identity": compute_document_hash(raw),
        "record_sha256": sha(reference / RUN_RECORD_FILENAME),
        "learner_metrics": {p.name: sha(p) for p in metrics_dir(reference).glob("learner-*.jsonl")},
    }


def pin_evaluator(cpu_ids):
    """Set the dedicated Linux child and its existing threads before worker spawn."""
    if not sys.platform.startswith("linux") or not hasattr(os, "sched_setaffinity"):
        raise ValueError("separate evaluation CPU allocation requires Linux")
    for task in Path("/proc/self/task").iterdir():
        try:
            tid = int(task.name)
            os.sched_setaffinity(tid, cpu_ids)
            if sorted(os.sched_getaffinity(tid)) != cpu_ids:
                raise ValueError("kernel restricted evaluation CPU allocation")
        except ProcessLookupError:  # A helper thread exited between enumeration and the call.
            continue


def benchmark(config, execution, pairs, eval_cpus=None):
    """Play real mirrored pairs without entering a scored evaluation namespace."""
    if eval_cpus is not None:
        pin_evaluator(eval_cpus)
    cpus = current_cpu_ids()
    if eval_cpus is not None and cpus != eval_cpus:
        raise ValueError("evaluation CPU allocation differs from request")
    start = monotonic()
    result = cmd_bench(config, execution=execution, n_pairs=pairs)
    end = monotonic()
    measurement = dict(result.to_dict(), call_start=start, call_end=end)
    if current_cpu_ids() != cpus:
        raise ValueError("evaluation CPU allocation changed during play")
    if cpus is not None:
        measurement["cpu_ids"] = cpus
    _atomic_write_json(config.parent / "active.json", measurement)
    return measurement


def check_coverage(window, active):
    """The play interval must cover ON even with all call overhead on either side."""
    start, end, elapsed = active["call_start"], active["call_end"], active["elapsed_seconds"]
    if not (
        0 < elapsed <= end - start
        and end - elapsed <= window["start_monotonic"]
        and start + elapsed >= window["end_monotonic"]
    ):
        raise ValueError("evaluation did not cover ON, repeat the pair with more --bench-pairs")


def active_evidence(result, config, execution, pairs, candidate):
    if (
        result["candidate_version"] != candidate["member"]
        or result["cells_benched"] <= 0
        or result["games_played"] != 2 * pairs * result["cells_benched"]
        or result["bench_pairs_per_cell"] != pairs
        or result["pairs_per_cell"] != config.pairs_per_cell
        or result["device"] != config.device
        or result["workers"] != execution.workers
        or result["torch_threads"] != execution.torch_threads
        or type(result.get("pairs_per_worker", 1)) is not int
        or result.get("pairs_per_worker", 1) != execution.pairs_per_worker
        or result["eval_sims"] != config.eval_sims
    ):
        raise ValueError("evaluation did not run under the requested execution")
    return dict(
        eval_device=config.device,
        eval_workers=execution.workers,
        eval_torch_threads=execution.torch_threads,
        eval_pairs_per_worker=execution.pairs_per_worker,
        eval_sims=config.eval_sims,
        eval_checkpoint=candidate,
        eval_games=result["games_played"],
        eval_call_start=result["call_start"],
        eval_call_end=result["call_end"],
        eval_elapsed=result["elapsed_seconds"],
    )


def run(
    seed: Path,
    reference: Path,
    output: Path,
    device: str,
    execution: EvalExecution,
    pairs: int,
    *,
    eval_cpus: list[int] | None = None,
):
    if output.exists() or output.is_symlink():
        raise ValueError("use a new trial directory")
    seed, reference, output = seed.resolve(), reference.resolve(), output.resolve()
    if output.is_relative_to(seed) or output.is_relative_to(reference):
        raise ValueError("use an output directory outside both input runs")
    config = replace(
        load_eval_config(ROOT / "configs/m4_eval.json"), run_dir=str(reference), device=device
    )
    if not config.production_schedule or not 1 <= pairs <= config.pairs_per_cell:
        raise ValueError("use the production evaluation schedule and 1–24 bench pairs per cell")
    training_cpus = current_cpu_ids()
    if eval_cpus is not None:
        validate_cpu_ids(eval_cpus)
        if training_cpus is None:
            raise ValueError("separate evaluation CPU allocation requires Linux")
    expected_cpus = training_cpus if eval_cpus is None else eval_cpus
    cfg, config_hash, snapshot = identify_seed(seed)
    candidate = identify_reference(reference, cfg)
    require_gpu()
    output.mkdir(mode=0o700)
    bench_config = output / "eval.json"
    _atomic_write_json(bench_config, config.to_dict())
    t = cfg.run.throughput
    counts = {"warmup_games": t.warmup_games, "measure_games": t.measure_games}
    windows = dict(counts)
    for side in ("harness_off", "harness_on"):
        root = output / side / seed.name
        shutil.copytree(seed, root, symlinks=True)
        if (
            fingerprint(root) != snapshot["sha256"]
            or identify_reference(reference, cfg) != candidate
            or load_eval_config(bench_config) != config
        ):
            raise ValueError("trial inputs changed before restore")
        print(f"{side} from {root}", flush=True)
        if current_cpu_ids() != training_cpus:
            raise ValueError("training CPU allocation changed before restore")
        active = side == "harness_on"
        if active:
            with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
                trial = pool.submit(benchmark, bench_config, execution, pairs, eval_cpus)
                marks = train(root, cfg, snapshot)
                result = trial.result()
            check_coverage(marks, result)
            marks.update(active_evidence(result, config, execution, pairs, candidate))
            if result.get("cpu_ids") != expected_cpus:
                raise ValueError("evaluation CPU allocation differs from request")
            if expected_cpus is not None:
                marks["eval_cpu_ids"] = result["cpu_ids"]
        else:
            marks = train(root, cfg, snapshot)
        if current_cpu_ids() != training_cpus:
            raise ValueError("training CPU allocation changed during restore")
        if training_cpus is not None:
            marks["training_cpu_ids"] = training_cpus
        marks.update(
            restored_checkpoint=snapshot,
            config_identity=config_hash,
            seeds={"run_seed": cfg.run.run_seed, "eval_seed": config.eval_seed},
            eval_active=active,
        )
        _atomic_write_json(output / f"{side}.json", marks)
        windows[side] = marks
    if (
        fingerprint(seed) != snapshot["sha256"]
        or identify_reference(reference, cfg) != candidate
        or load_eval_config(bench_config) != config
    ):
        raise ValueError("trial inputs changed")
    if windows["harness_off"]["end_monotonic"] > windows["harness_on"]["eval_call_start"]:
        raise ValueError("evaluation started before OFF finished")
    verdict = compare_liveness_throughput(
        windows,
        throughput_counts=counts,
        eval_device=device,
        eval_execution={
            "workers": execution.workers,
            "torch_threads": execution.torch_threads,
            "pairs_per_worker": execution.pairs_per_worker,
            "device": device,
            **({"cpu_ids": expected_cpus} if expected_cpus is not None else {}),
        },
    )
    if verdict["throughput_reason"] is not None:
        raise ValueError(verdict["throughput_reason"])
    _atomic_write_json(output / "verdict.json", verdict)
    _atomic_write_json(output / "windows.json", windows)
    return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path, help="immutable M5 seed spike")
    parser.add_argument("reference", type=Path, help="frozen published evaluation run")
    parser.add_argument("output", type=Path, help="new private trial directory")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), required=True, help="evaluation device"
    )
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--pairs-per-worker", type=int, default=1, help="active pairs per process")
    parser.add_argument("--torch-threads", type=int, required=True)
    parser.add_argument("--bench-pairs", type=int, required=True, help="mirrored pairs per cell")
    parser.add_argument(
        "--eval-cpus", type=int, nargs="+", help="sorted logical CPUs for evaluation only (Linux)"
    )
    args = parser.parse_args()
    try:
        verdict = run(
            args.seed,
            args.reference,
            args.output,
            args.device,
            EvalExecution(
                workers=args.workers,
                torch_threads=args.torch_threads,
                pairs_per_worker=args.pairs_per_worker,
            ),
            args.bench_pairs,
            eval_cpus=args.eval_cpus,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(verdict, indent=2, allow_nan=False))
    return int(verdict["throughput_breached"])


if __name__ == "__main__":
    raise SystemExit(main())
