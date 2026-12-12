"""Render a completed M5 acceptance spike on the designated CUDA host."""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.acceptance import AcceptanceReport, verify_acceptance  # noqa: E402
from core.metrics import iter_epoch_records  # noqa: E402
from core.observability import WindowedRun, reduce_run  # noqa: E402
from core.run_identity import (  # noqa: E402
    LaunchConfig,
    compute_document_hash,
    load_launch_config,
    read_stored_config_document,
)
from games.registry import build_game_factory  # noqa: E402
from scripts.bench_leaf_batch import (  # noqa: E402
    CONFIG,
    measure,
    require_gpu,
    validate_hardware,
)


def render(
    root: Path,
    cfg: LaunchConfig,
    digest: str,
    window: WindowedRun,
    verdict: AcceptanceReport,
    hardware: dict,
    learner_amp: float | None,
) -> str:
    """Format the measured window. Only the planning estimates are derived here."""
    if window.reason:
        raise ValueError(f"{window.reason}: rerun longer without changing the measurement window")
    train = cfg.run.training
    floor = cfg.run.throughput.min_measured_games_per_hour
    w = window

    def hours(n: float, per_hour: float | None) -> str:
        return f"{n / per_hour:.2f} h" if per_hour and per_hour > 0 else "unavailable"

    def pace(steps_per_hour: float | None) -> str:
        return (
            f"{hours(train.publish_interval, steps_per_hour)} per publish, "
            f"{hours(train.publish_interval * train.checkpoint_count, steps_per_hour)} total"
        )

    stored = w.stored_positions_per_hour
    measured = None if w.learner_steps_per_sec is None else 3600 * w.learner_steps_per_sec
    date = datetime.fromtimestamp(w.window_end, UTC).date()
    lines = [
        "# M5 throughput acceptance",
        "",
        f"**Verdict — {'PASS' if verdict.passed else 'FAIL'}** on {date} UTC.",
        "",
        f"Run `{root.name}` on {hardware['gpu_name']} with PyTorch {hardware['torch_version']}.",
        f"Stored config SHA-256 `{digest}`.",
        "",
        "## Measurement",
        "",
        f"Window ({w.window_start}, {w.window_end}] UTC epoch seconds, games "
        f"({w.start_game_ordinal}, {w.end_game_ordinal}].",
        f"The later start condition was `{w.binding_condition}`. "
        f"The window contains {w.games_in_window} completed games.",
        "",
        "| Measurement | Value |",
        "| --- | --- |",
        f"| Games/GPU-hour | {w.games_per_hour} against a floor of {floor} |",
        f"| Stored positions/hour | {stored} |",
        f"| Fill {train.replay_window:,} positions | {hours(train.replay_window, stored)} |",
        f"| Simulations/s | {w.sims_per_sec} |",
        f"| Network evaluations/s | {w.net_evals_per_sec} |",
        f"| Learner steps/s | {w.learner_steps_per_sec} |",
        f"| Learner steps in window | {w.learner_steps_in_window} |",
        f"| End replay ratio | {w.replay_ratio_at_window_end} |",
        f"| Full / mid / fast plies | {w.moves_full_512} / {w.moves_mid_256} / {w.moves_fast_64} |",
        f"| Mid fraction after opening | {w.mid_tier_fraction} |",
        f"| Stored / played¹ | {w.stored_positions_per_game} / {w.played_positions_per_game} |",
        f"| Batch cap / mean fill | {cfg.run.self_play.leaf_batch_size} / {w.mean_batch_fill} |",
        f"| Batch fill percentile bounds | {w.batch_fill_percentiles} |",
        f"| Device / real CUDA | {cfg.device} / {w.is_cuda} |",
        f"| Observed actor AMP / learner AMP | {w.actor_amp_active} / {learner_amp} |",
        "",
        "¹ Mean positions per game.\n\nForward-pass histogram",
        "",
    ]
    for bucket, value in (w.inference_batch_sizes or {}).items():
        lines.append(f"- `{bucket}` — {value}")
    if w.unavailable:
        lines.extend(["", f"Unavailable measurements and reasons — `{w.unavailable}`."])
    lines.extend(
        [
            "",
            "M2.5 projected 151.2 games/hour at fixed 128 simulations with all plies",
            "stored and batch 1. The two rates are not directly comparable.",
            "",
            "## Conditional M5.5 schedule",
            "",
            f"At {train.publish_interval} steps per publish and K = {train.checkpoint_count}, "
            f"the budget is {train.publish_interval * train.checkpoint_count:,} steps.",
            "The window can include zero paced updates. The end replay ratio uses",
            "actor-side stored positions and cannot prove that pacing was exercised.",
            "",
            f"- Observed learner rate — {pace(measured)}.",
        ]
    )
    for ratio in (3, 4):
        lines.append(
            f"- If storage throughput holds at replay ratio {ratio} — "
            f"{pace(stored * ratio / train.batch_size if stored else None)}."
        )
    lines.extend(["", "## Verification", "", "```text", verdict.render(), "```", ""])
    if not verdict.passed:
        lines.extend(
            [
                "Return to §12 for a design review before M5.5.",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    require_gpu()
    root = args.run_dir
    raw, cfg = read_stored_config_document(root)
    if cfg != load_launch_config(CONFIG) or not cfg.run.self_play.playout_cap_randomization:
        parser.error("the run must use the checked-in M5 production config")
    records = list(iter_epoch_records(root, "orchestrator"))
    if [r["kind"] for r in records] != ["segment_start", "spike_stop", "segment_end"]:
        parser.error("need a completed fresh spike without forced shutdown")
    validate_hardware(records[0])
    window = measure(root, cfg)
    if window.reason:
        parser.error(f"{window.reason}: rerun longer")
    verdict = verify_acceptance(
        root, build_game_factory(cfg.run)(), cfg.run, spike=True, num_actors=cfg.num_actors
    )
    report = render(
        root,
        cfg,
        compute_document_hash(raw),
        window,
        verdict,
        records[0],
        reduce_run(root).gauges.get("learner_amp_active"),
    )
    if args.out:
        args.out.write_text(report)
    print(report)
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
