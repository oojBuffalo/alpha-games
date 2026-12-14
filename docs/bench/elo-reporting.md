# Time to fit an evaluation report

The evaluator scores a member, then recomputes the joint Elo curve
and its confidence intervals from all completed members. The final
30-member report fits 94 ratings to 438 cells, once for the point
estimate and once for each of 1,999 paired bootstrap replicates.
Game benchmarks exclude this work. A slow report can still delay
evaluation of the next member.

## Same bisection result

Each coordinate update searches for the rating whose expected score
matches its observed score, holding all other ratings fixed. In
[the fitter](../../core/elo.py), up to five Newton steps predict which
half to take in each of the first 48 bisections. The estimate itself
never becomes a rating.

Run those 48 halvings on a copy of the bracket. If the resulting
endpoints are `a` and `b`, every proposed lower midpoint was at most
`a` and every proposed upper midpoint was at least `b`. Expected score
increases with rating. Checking `expected(a) < actual <= expected(b)`
with the original sum verifies all 48 decisions, including the side of
an exact tie. On a miss the fitter starts over from the untouched
bracket. Once a midpoint rounds to an endpoint, either update yields
the same final midpoint.

## Full synthetic schedules

On 2026-12-14 UTC, the CPU test used CPython 3.12.10 on an Apple M3 Pro
and the three illustrative trajectories from the
[joint precision diagnostic](../../scripts/verify_joint_precision.py).
All forms start at 100 Elo. Each scenario draws 24 pairs of independent
win/loss outcomes per cell, then resamples the pairs together. The
assumed strengths and outcomes serve only to exercise the calculation.

| Final assumed Elo | Original s | Updated s | Speedup |
| ---: | ---: | ---: | ---: |
| 900 | 3433.43 | 638.22 | 5.38× |
| 1,300 | 3692.02 | 688.36 | 5.36× |
| 1,800 | 4262.36 | 839.88 | 5.07× |

The timer covers the point fit and all warm-started resamples, excluding
game play, file I/O and the final summaries. Each table entry is the elapsed time
for one run. The original cases ran concurrently. A fourth process ran
the updated cases in sequence. Other tests ran concurrently, so CPU load varied.
These timings do not establish GPU throughput, lag or production
readiness.

All 564,000 ratings (94 binary64 values × 2,000 fits × 3 scenarios)
matched the output of the
[original implementation](https://github.com/oojBuffalo/alpha-games/blob/92426468a6eab438498be02350e3d9ff0b72205f/core/elo.py) bit for bit.
The per-checkpoint intervals, final contrast, confidence interval,
decision and trend statistics agreed as well. The SHA-256 digests below
cover the ratings, sorted by agent within each fit, point estimate first.

| Final assumed Elo | SHA-256 of both rating streams |
| ---: | --- |
| 900 | `24b40bdb084123791b33f8bbd33dfb7a96eb7dd5df4f3aa69e26838da6f28ab0` |
| 1,300 | `d55709701685dec92237102303ce07b43c9d6203cf6e770a5189a043478abd04` |
| 1,800 | `cdd1ae4d7a7ad89c6c98249b73e7e68f5e0ddedbfd3ab3f07e3ff5d71fe17609` |

The [coordinate tests](../../tests/test_elo_bisection.py) include wrong
predictions, expanded brackets, draws and mixed-direction matches.
A separate end-to-end check regenerated the 1,999-replicate report
from 936 actual micro-board pairs across three test checkpoints. The
CLI produced byte-identical Elo and verdict files.

## Reproduce one scenario

Run this from each checkout on the same interpreter. Substitute
`1300` or `1800` for `900` to check the other trajectories. The
example resamples the score of each mirrored pair directly. A full
report resamples the records carrying those scores. The example reproduced
all three digests.

```sh
python3 - 900 <<'PY'
import hashlib, random, struct, sys, time
from core.elo import fit_elo
from core.eval_run import required_cell_ids
from core.eval_stats import bootstrap_seed
from core.seeding import derive_seed
from games.registry import build_eval_profile

end = int(sys.argv[1])
profile = build_eval_profile("blokus_duo")
truth = {"random": 0, "largest-piece": 120, "mobility": 250, "uct-rollout-v1": 380}
stream = random.Random(4096)
cells = {}
for j in range(1, 31):
    for f in (5, 6, 7):
        truth[f"rung{f}-v1-{j}"] = 100 + (end - 100) * (j - 1) / 29
    for cid in required_cell_ids(j, profile, tuple(range(1, j + 1)), 30,
                                 (5, 6, 7), eval_sims=512):
        a, b = cid.split("|")
        p = 1 / (1 + 10 ** ((truth[b] - truth[a]) / 400))
        cells[cid] = [(stream.random() < p) + (stream.random() < p) for _ in range(24)]
assert len(cells) == 438

def fit(rng=None, start=None):
    matches = []
    for cid in sorted(cells):
        scores = cells[cid]
        if rng is not None:
            scores = rng.choices(scores, k=len(scores))
        matches.append((*cid.split("|"), sum(scores), 48))
    return fit_elo(matches, anchor="random", initial_ratings=start)

t = time.perf_counter()
point = fit()
rows = [point]
for i in range(1999):
    seed = derive_seed(bootstrap_seed(271828), "replicate", i)
    rows.append(fit(random.Random(seed), point))
print("elapsed", time.perf_counter() - t)
data = b"".join(struct.pack(">d", row[a]) for row in rows for a in sorted(point))
print(len(data), hashlib.sha256(data).hexdigest())
PY
```
