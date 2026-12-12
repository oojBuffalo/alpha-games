"""Run the pre-registered M5 sweep on the 4060 Ti. See docs/bench/m5-leaf-batch.md."""

from __future__ import annotations

import argparse
import json
import math
import random
import signal
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.amp import AmpMode, amp_evaluator  # noqa: E402
from core.mcts import MCTS  # noqa: E402
from core.metrics import iter_epoch_records  # noqa: E402
from core.network import Network, NetworkConfig, make_batched_network_evaluator  # noqa: E402
from core.observability import WindowedRun, reduce_run, reduce_window  # noqa: E402
from core.run_identity import (  # noqa: E402
    LaunchConfig,
    compute_document_hash,
    load_launch_config,
    read_stored_config_document,
)
from core.seeding import net_init_seed  # noqa: E402
from games.blokus_duo import BlokusDuo  # noqa: E402
from scripts.bench_train_step import require_canonical_hardware, require_cuda  # noqa: E402
from scripts.run_selfplay import cmd_launch  # noqa: E402

LADDER = (1, 2, 4, 8, 16, 32, 64)
CONFIG = ROOT / "configs/blokus_duo.json"
PROTOCOL = ROOT / "docs/bench/m5-leaf-batch.md"
RESULTS = "## Measurement results"
Visits = dict[int, int]


def require_gpu() -> str:
    require_cuda()
    name = torch.cuda.get_device_name(0)
    require_canonical_hardware(name, torch.cuda.get_device_properties(0).total_memory)
    return name


def validate_hardware(start: dict) -> None:
    """Never certify another host's evidence just because the reader has CUDA."""
    if start.get("is_cuda") is not True or not start.get("torch_version"):
        raise ValueError("missing recorded CUDA hardware or PyTorch version")
    require_canonical_hardware(start.get("gpu_name", ""), start.get("gpu_memory_bytes", 0))


def select_batch(rates: Mapping[int, float]) -> int:
    """Apply the rule on unrounded observations. Never rank a missing point."""
    if set(rates) != set(LADDER) or not all(math.isfinite(r) and r > 0 for r in rates.values()):
        raise ValueError("need a positive finite rate at every registered batch size")
    best = max(rates.values())
    return min(b for b in LADDER if rates[b] >= 0.95 * best)


def agreement(reference: Visits, candidate: Visits) -> tuple[bool, float]:
    """Compare normalized root visit counts over the union of sparse supports."""

    def top(row: Visits) -> int:
        if not row or min(row.values()) < 0 or sum(row.values()) <= 0:
            raise ValueError("expected nonnegative visits with positive mass")
        return min(row, key=lambda a: (-row[a], a))

    same = top(reference) == top(candidate)
    n, m = sum(reference.values()), sum(candidate.values())
    tv = 0.5 * math.fsum(
        abs(reference.get(a, 0) / n - candidate.get(a, 0) / m)
        for a in reference.keys() | candidate.keys()
    )
    return same, tv


def diagnostics(seed: int) -> dict[int, tuple[float, float]]:
    """Search identical positions with identical weights outside every timed run."""
    game = BlokusDuo()
    rng = random.Random(seed)
    torch.manual_seed(net_init_seed(seed))
    net = Network(NetworkConfig.from_game(game))
    evaluate = amp_evaluator(
        make_batched_network_evaluator(net, game, "cuda"), AmpMode.resolve("cuda")
    )
    state = game.initial_state()
    samples = {batch: [] for batch in LADDER}
    for _ in range(50):
        if game.is_terminal(state):
            state = game.initial_state()
        for batch in LADDER:
            search = MCTS(game, evaluate_batch=evaluate)
            search.run(64, state, batch_size=batch)
            visits = search.action_visit_counts()
            if batch == 1:
                reference = visits
            samples[batch].append(agreement(reference, visits))
        state = game.apply(state, rng.choice(sorted(game.legal_moves(state))))
    return {
        b: (sum(s for s, _ in rows) / len(rows), math.fsum(d for _, d in rows) / len(rows))
        for b, rows in samples.items()
    }


def candidate_config(base: LaunchConfig, batch: int) -> LaunchConfig:
    """Use the production profile. Vary only the registered leaf-batch size."""
    if batch not in LADDER:
        raise ValueError("unregistered leaf batch")
    play = replace(
        base.run.self_play, sims=512, playout_cap_randomization=True, leaf_batch_size=batch
    )
    return replace(base, run=replace(base.run, self_play=play))


def measure(root: Path, config: LaunchConfig) -> WindowedRun:
    training, protocol = config.run.training, config.run.throughput
    return reduce_window(
        root,
        warmup_games=protocol.warmup_games,
        measure_games=protocol.measure_games,
        replay_warmup_positions=training.replay_warmup_positions,
        batch_size=training.batch_size,
    )


@dataclass(frozen=True)
class Point:
    root: Path
    digest: str
    window: WindowedRun


def read_point(root: Path, expected: LaunchConfig) -> Point:
    raw, actual = read_stored_config_document(root)
    if actual != expected:
        raise ValueError(f"{root}: run config differs from the registered candidate")
    records = list(iter_epoch_records(root, "orchestrator"))
    if [r["kind"] for r in records] != ["segment_start", "spike_stop", "segment_end"]:
        raise ValueError(f"{root}: expected one clean, bounded spike")
    validate_hardware(records[0])
    totals = reduce_run(root)
    stop = records[1]
    if not (350 <= stop["target"] <= stop["games_completed"] <= totals.totals["games_completed"]):
        raise ValueError(f"{root}: invalid bounded stop")
    window = measure(root, actual)
    if window.reason:
        raise ValueError(f"{root}: {window.reason}, rerun longer")
    if (
        window.is_cuda is not True
        or window.actor_amp_active is not True
        or (totals.gauges.get("learner_amp_active") != 1)
    ):
        raise ValueError(f"{root}: missing CUDA or AMP evidence")
    for actor in range(actual.num_actors):
        if not any(
            r.get("series") == "actor_amp_active"
            and r["value"] == 1
            and r["timestamp"] <= window.window_end
            for r in iter_epoch_records(root, f"actor-{actor}")
        ):
            raise ValueError(f"{root}: missing actor {actor} AMP observation")
    if (
        not window.inference_batch_sizes
        or not window.mean_batch_fill
        or not window.stored_positions_per_hour
        or window.games_in_window != actual.run.throughput.measure_games
    ):
        raise ValueError(f"{root}: incomplete measurement {window.unavailable}")
    return Point(root, compute_document_hash(raw), window)


def launch(config: LaunchConfig, games: int) -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "launch.json"
        path.write_text(json.dumps(config.to_dict()))
        launched = cmd_launch(path, spike_games=games, block=True)
    root = launched.metrics_writer.run_dir
    # IPC permits SIGTERM during interpreter teardown after clean child exit.
    if any(child.exitcode not in (0, -signal.SIGTERM) for child in launched.all_processes()):
        raise RuntimeError(f"{root}: child exited abnormally")
    return root


def render(points: dict[int, Point], comparisons: dict[int, tuple[float, float]], gpu: str) -> str:
    selected = select_batch({b: p.window.games_per_hour for b, p in points.items()})
    lines = [
        PROTOCOL.read_text().split(RESULTS)[0].rstrip(),
        "",
        RESULTS,
        "",
        f"{datetime.now(UTC).date()} UTC, {gpu}, PyTorch {torch.__version__}.",
        "",
        f"**Selected leaf batch size = {selected}**",
        "",
        "| Leaves | Games/GPU-hour | Stored/hour | Mean fill | Top-1 agreement | Mean TV |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in LADDER:
        w = points[b].window
        top, tv = comparisons[b]
        lines.append(
            f"| {b} | {w.games_per_hour:.6f} | {w.stored_positions_per_hour:.2f} | "
            f"{w.mean_batch_fill:.3f} | {top:.2%} | {tv:.6f} |"
        )
    lines += [
        "",
        "Forward-pass counts by batch size. Each row covers its measured window.",
        "",
        "| Leaves | 1 | 2–3 | 4–7 | 8–15 | 16–31 | 32–63 | 64+ |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in LADDER:
        sizes = points[b].window.inference_batch_sizes
        lines.append(f"| {b} | " + " | ".join(str(int(v)) for v in sizes.values()) + " |")
    lines += [
        "",
        "### Preserved runs",
        "",
        "| Leaves | Run ID | Config SHA-256 |",
        "| ---: | --- | --- |",
    ]
    for b, p in points.items():
        lines.append(f"| {b} | `{p.root.name}` | `{p.digest}` |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--spike-games", type=int, default=350)
    parser.add_argument(
        "--reuse",
        type=Path,
        action="append",
        default=[],
        help="reuse one completed point after interruption, never resume training",
    )
    args = parser.parse_args()
    if args.spike_games < 350:
        parser.error("use at least 350 games per candidate")
    gpu = require_gpu()
    base = load_launch_config(CONFIG)
    points = {}
    for root in args.reuse:
        _, cfg = read_stored_config_document(root)
        b = cfg.run.self_play.leaf_batch_size
        if b in points:
            parser.error(f"duplicate batch {b}")
        points[b] = read_point(root, candidate_config(base, b))
    for b in LADDER:
        if b not in points:
            print(f"Launching batch {b}", flush=True)
            cfg = candidate_config(base, b)
            root = launch(cfg, args.spike_games)
            print(f"Finished batch {b} in {root}", flush=True)
            points[b] = read_point(root, cfg)
        print(f"Batch {b}: {points[b].window.games_per_hour} games/GPU-hour", flush=True)
    report = render(points, diagnostics(base.run.run_seed), gpu)
    if args.out:
        args.out.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
