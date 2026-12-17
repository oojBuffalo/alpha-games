# Live evaluation progress during catch-up

After the last training checkpoint, the saved backlog could remain
unchanged for the rest of evaluation. In [one run](service-live.json)
the file still said 23 when only 5 checkpoints remained. A fresh
`--liveness` read could compute the right value from the manifest.

## When the monitor writes

The evaluator signals its monitor as the contiguous prefix advances,
before entering the report callback. This works with or without a
callback. The existing monitor writes `eval/liveness.json` on the next
successful tick. Consecutive completions can share a refresh. A failed
write stays pending, and shutdown still forces a last refresh.

The saved count is a point-in-time observation. Read the durable
`liveness.jsonl` samples to check lag at each publication. The current
backlog can reach zero even if those samples show a breach.

## Reproduction

Two fresh CPU runs on the small board started the evaluator before
version 1. Each used four actors, 6,000 learner steps, 30 publications,
two evaluation workers, one Torch thread, 12 concurrent pairs per worker,
4 simulations, 24 pairs per cell and 1,999 bootstrap replicates. Both
used the same seed. The training runs are independent.

| Build | Actor games | Reports at training exit | Peak lag | Final lag |
| --- | ---: | ---: | ---: | ---: |
| [Original](https://github.com/oojBuffalo/alpha-games/commit/4c144565486f466ec4ee7d60be9ea3e77c2e50e5) | 3,968 | 6 | 23 | 0 |
| [With refresh](https://github.com/oojBuffalo/alpha-games/commit/2718c5e4a65ee7460b45153883ac819d4ab1891d) | 3,959 | 6 | 23 | 0 |

For each [observation](catch-up-snapshots.json), read the manifest,
liveness summary, publication log and verdict twice, with a fresh
backlog calculation in between. Retain only observations whose input
bytes did not change across the two reads. Starting from member 1,
stop at the first member without a complete set of cells. Subtract
the length of the complete prefix from 30.

The four spot checks on the original build found the same stale value.
On the [updated build](catch-up-live.json) the observer sampled new
summary writes throughout catch-up. All 24 stable observations
matched the independent count, from 23 outstanding checkpoints to
zero. In every sample, the evaluator had finished one more member
than the published report covered. A newly completed member can
still take until the next successful monitor tick to appear.

Both runs finished all 438 cells and 10,512 mirrored pairs. We rebuilt
the 30 publication lags and 29 training intervals. Replaying the report
serially reproduced each run's own curve and verdict byte for byte.
Restarting training and evaluation added no games or pairs. Both
lag breaches remained visible. These short CPU searches cannot
establish the production verdict or GPU throughput.
