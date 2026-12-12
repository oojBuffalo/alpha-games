"""Render a completed M5 acceptance spike on the designated CUDA host."""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.acceptance import AcceptanceReport, fresh_run_id, verify_acceptance  # noqa: E402
from core.metrics import iter_epoch_records  # noqa: E402
from core.observability import PublishTiming, WindowedRun, observed_learner_amp  # noqa: E402
from core.run_identity import (  # noqa: E402
    LaunchConfig,
    compute_document_hash,
    load_launch_config,
    read_stored_config_document,
)
from games.registry import build_game_factory  # noqa: E402
from scripts.bench_leaf_batch import (  # noqa: E402
    CONFIG,
    PROTOCOL,
    measure,
    recorded_selection,
    require_gpu,
    validate_hardware,
)


def render(
    run_id: str,
    cfg: LaunchConfig,
    digest: str,
    window: WindowedRun,
    verdict: AcceptanceReport,
    hardware: dict,
    learner_amp: bool | None,
) -> str:
    """Format the measured window and its conditional planning estimates."""
    if window.reason:
        raise ValueError(f"{window.reason}: rerun longer without changing the measurement window")
    train = cfg.run.training
    floor = cfg.run.throughput.min_measured_games_per_hour
    w = window

    def hours(value: float | None) -> str:
        return f"{value:.2f} h" if value is not None else "unavailable"

    def pace(estimate: PublishTiming | None) -> str:
        if estimate is None:
            return "unavailable"
        return f"{hours(estimate.per_publish)} per publish, {hours(estimate.total)} total"

    schedule = w.schedule(train)
    date = datetime.fromtimestamp(w.window_end, UTC).date()
    lines = [
        "# M5 throughput acceptance",
        "",
        f"**Verdict — {'PASS' if verdict.passed else 'FAIL'}** on {date} UTC.",
        "",
        f"Run `{run_id}` on {hardware['gpu_name']} with PyTorch {hardware['torch_version']}.",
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
        f"| Stored positions/hour | {w.stored_positions_per_hour} |",
        f"| Fill {train.replay_window:,} positions | {hours(schedule.replay_fill_hours)} |",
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
            f"the budget is {schedule.total_steps:,} steps.",
            "The window can include zero paced updates. The end replay ratio uses",
            "actor-side stored positions and cannot prove that pacing was exercised.",
            "",
            f"- Observed learner rate — {pace(schedule.observed)}.",
        ]
    )
    for ratio, projection in schedule.by_replay_ratio.items():
        lines.append(f"- If storage throughput holds at replay ratio {ratio} — {pace(projection)}.")
    lines.extend(["", "## Verification", "", "```text", verdict.render(), "```", ""])
    if not verdict.passed:
        lines.extend(
            [
                "Return to §12 for a design review before M5.5.",
                "",
            ]
        )
    return "\n".join(lines)


def validate_acceptance_run(root: Path, config: LaunchConfig, report: str) -> str:
    """The selected sweep point cannot double as the independent acceptance run."""
    batch, swept_ids = recorded_selection(report, config)
    play = config.run.self_play
    if (
        not play.playout_cap_randomization
        or play.sims != 512
        or batch <= 1
        or play.leaf_batch_size != batch
    ):
        raise ValueError("the production config must enable D6 with the measured batched winner")
    run_id = fresh_run_id(root)
    if run_id in swept_ids:
        raise ValueError("acceptance requires a separate run after the sweep")
    return run_id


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
    try:
        run_id = validate_acceptance_run(root, cfg, PROTOCOL.read_text())
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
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
        run_id,
        cfg,
        compute_document_hash(raw),
        window,
        verdict,
        records[0],
        observed_learner_amp(root, window.window_end),
    )
    if args.out:
        args.out.write_text(report)
    print(report)
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
