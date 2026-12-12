# M5 leaf batch sweep

## Protocol fixed before measurement

Run 1, 2, 4, 8, 16, 32 and 64 leaves per forward pass in order on the
RTX 4060 Ti 16 GB. Each point starts a fresh full-board run with four
actors and a shared learner. Use seed 4096, D6 PCR (512/256/64), D12
storage and the run-wide 350-game stop. Keep the original run directories.

Start after both 50 completed games and 1,024 stored positions. Measure
the next 200 completed games. Incomplete windows require a longer fresh
run. Keep the same window and never rank a partial ladder.

Record games/GPU-hour, stored positions/hour and the batch-fill histogram.
For search agreement, take 50 nonterminal positions in sequence from
uniform random playouts with seed 4096. Restart at the initial state
after a terminal position. Use identical seeded initial weights, CUDA
autocast, no root noise and a fresh 64-simulation search per position.
Report top-1 agreement (lowest action ID breaks ties) and mean total
variation distance from batch 1 over normalized root visits.

Select the smallest batch reaching at least 95% of the best unrounded
games/GPU-hour. Smaller wins ties. Search agreement is diagnostic only.
Batch 1 remains the control. If it wins, report that outcome and revisit
the §12 requirement for batching before claiming M5 acceptance.

The separate acceptance spike requires all three tiers in its measured
window and a mid-tier fraction in [0.15, 0.35] after the opening plies.
This band checks for a gross scheduling error. It does not test playing
strength or determine the sweep winner.
