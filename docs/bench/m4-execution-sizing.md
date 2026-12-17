# Placement-scan evaluation sizing at S = 512

On 2026-12-13 UTC, four CUDA workers with two intra-op threads each played
**86.787 games/hour**. This was the fastest CUDA setting under the
[recorded rule](https://github.com/oojBuffalo/alpha-games/pull/122).
It beat four one-thread workers by 0.162 seconds across 26 games.
A single sample per setting gives little evidence of a real difference
between those two settings.

At that rate, the 624 games for member 2 would take **7.19 hours**.
The [M4 reference run](m4-exit-bench.md) published members 1 and 2
1.128 hours apart. All twelve projections exceed that gap. They also
exceed the [M5 storage-based estimates](https://github.com/oojBuffalo/alpha-games/blob/c26e8b68fc47c65c78b48a8bad8e557b7f3487b6/docs/bench/m5-throughput.md) of 2.28–3.05 h
between publishes. This suggests a backlog. Only actual publish samples
can establish a §9 pin 11 lag breach.

## Same checkpoints and matchups

The benchmark used commit `dd2a828` on the i7-8700K (6 cores, 12 logical
CPUs), RTX 4060 Ti 16 GB and PyTorch 2.13.0+cu130 under WSL. Each trial
ran alone. The October run supplied the same published checkpoints as
the original M4 benchmark. The SHA-256 hashes of both checkpoints, the
training config, run record and learner logs stayed unchanged.

- Run `blokus_duo-20261022T070444222635-1fa824aa4f67`
- Member 1 `5184ba808cdd5801eb1210ac46d966e4d5f8ab546ba9a25190da31896cdf2c4d`
- Member 2 `88f8955cf6e9aa6b300adb563c4f844dfe6420e06ad6b7db51096bf0a132e5c4`

Each trial played one mirrored pair in every required cell for member 2.
Forms 5, 6 and 7 faced rungs 1–4, and form 7 also faced member 1.
The sample was 13 cells × 2 games. The projection uses 13 cells ×
24 pairs × 2 games. Later members can require more cells.
The harness timed aggregate wall time across workers. The table divides
26 by elapsed hours for games/hour, then divides 624 by that rate for
hours/checkpoint. Calculations use unrounded values.

| Device | Workers | Threads each | Elapsed s | s/game | Games/h | h/checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 1 | 1 | 3780.084 | 145.388 | 24.761 | 25.201 |
| CPU | 1 | 2 | 3375.064 | 129.810 | 27.733 | 22.500 |
| CPU | 2 | 1 | 2258.271 | 86.857 | 41.448 | 15.055 |
| CPU | 2 | 2 | 2111.228 | 81.201 | 44.334 | 14.075 |
| CPU | 4 | 1 | 1545.934 | 59.459 | 60.546 | 10.306 |
| CPU | 4 | 2 | 1431.914 | 55.074 | 65.367 | 9.546 |
| CUDA | 1 | 1 | 2567.639 | 98.755 | 36.454 | 17.118 |
| CUDA | 1 | 2 | 2594.840 | 99.802 | 36.072 | 17.299 |
| CUDA | 2 | 1 | 1630.331 | 62.705 | 57.412 | 10.869 |
| CUDA | 2 | 2 | 1636.296 | 62.934 | 57.202 | 10.909 |
| CUDA | 4 | 1 | 1078.662 | 41.487 | 86.774 | 7.191 |
| CUDA | 4 | 2 | 1078.500 | 41.481 | 86.787 | 7.190 |

## Reproduction

Copy `configs/m4_eval.json` to separate CPU and CUDA files outside the
source tree. In both, set `run_dir` to the reference directory above.
Set `device` to `cpu` or `cuda` respectively. Leave the other keys
unchanged, including seed 271828 and the production 512 simulations.

Use each combination of workers (1, 2, 4) and threads (1, 2), CPU then
CUDA at each combination. The measurement invoked the CLI's `cmd_bench`
handler in a fresh process per trial to retain unrounded values. Its
command-line equivalent is

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 scripts/run_eval.py "$EVAL_CONFIG" --bench --bench-pairs 1 \
  --workers "$WORKERS" --torch-threads "$THREADS"
```

The fastest aggregate CUDA rate selects the paired preflight execution,
with fewer workers then fewer threads breaking exact ties. This read-only
benchmark creates no scored cells. It cannot measure the effect of
evaluation on concurrent training.
