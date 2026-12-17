# Reading frozen CUDA results in one transfer

## Scope

Use the same frozen FP32 graph as the [previous build](frozen-cuda-evaluation.md).
A search leaf needs the value and an ordered list of raw legal logits.
The previous worker waited for a scalar read before it queued the legal
gather. Upload the legal IDs before replay and read one flat vector
afterward. One element holds the value and the remaining elements
follow the caller's legal action order. Preserve all filtered openings.
An empty list still returns the value. The input and legal IDs stay
alive through the read. Only the frozen CUDA path changes.

## Exploratory measurement

On the same RTX 4060 Ti, use the two October checkpoints on the combined
build `c16bf4f` with one torch thread. Compare four implementations in
rotating order over four repeats per checkpoint. Check 50 nonterminal
states from uniform random play (seed 4096), then a restricted opening.
Compare the value and all legal logits exactly against eager inference.
Each timing covers six fresh 512-simulation searches at state indices
0, 10 and 20, with uniform and network priors. Verify the chosen move,
visit counts and action values against the original graph path for
every repeat. Synchronize CUDA before and after each group.

The [record](frozen-read-probe.json) contains seconds in run order for
each method, medians, chosen moves and checkpoint hashes. The alternatives
included pinned host staging and a fixed-size transfer inside a graph.
These were exploratory implementations only. The one-read variant
kept variable-length inputs and had the lowest median for both members.

| Member | Prior graph, s | One read, s | Reduction |
| ---: | ---: | ---: | ---: |
| 1 | 2.886 | 2.618 | 9.29% |
| 2 | 3.318 | 3.026 | 8.80% |

Both members passed every exact comparison. These short search timings
exclude capture and serve only to select the implementation for testing.

## Full-match checks set before sizing

Run the combined build with the [actor measurement plan](https://github.com/oojBuffalo/alpha-games/blob/c74b77bcdb842d620145368e251f2eff1b6d4d6b/docs/bench/actor-hardware.md).
Use the same 13 mirrored reference pairs and require the recorded
actions, scores and seeds to match. Exercise the new path on both
checkpoint architectures in the CUDA regression suite. Keep the
execution grid, trial order, coverage rule and 5% limit from the
[previous plan](frozen-cuda-evaluation.md#execution-and-decisions-set-before-the-grid).
Record both the October sizing comparison and the new publish interval.
A successful short search alone cannot qualify production.
