# Scheduling overhead in the evaluation watch

The watch checks every available member on each poll. With 29
members already complete, 423 calls to check a cell would each
read and validate the whole manifest again after registration.
Test whether the parent can read the pending set from that same
registration, under the same lock, without caching across calls.
Keep the durability barrier even for an existing member.

## Plan

Use the [Micro-Blokus rehearsal](parallel-reports.md#five-complete-reports)
with 30 members, 438 completed cells and four search simulations.
Check the original snapshot first. Derive a second manifest by
removing only member 30 and its 15 entries from a temporary copy.
Supply the corresponding list of available versions at each
size. Compare a steady poll with 29 members to a final catch-up
poll with all 30.

- Measure the parent scheduling functions for serial play and
  pool play. No model, worker or game should be needed. Include
  registration, validation, syncs, pending-cell selection,
  settling members and flushing a recording callback. Exclude
  checkpoint discovery, startup verification, sleep, lag monitoring
  and fitting reports.
- Count manifest reads and syncs outside the timed calls. Require
  one durable acknowledgement per member, zero writes of the
  manifest, zero played pairs and byte-identical manifest contents.
  Expect one callback for the latest member on relaunch and none
  on a repeat. Confirm that an already completed cell can never
  enter the play queue.
- Warm up each case. Run both builds three times each in two
  blocks with opposite build order. Record each poll separately
  in wall and process CPU time. Keep the change only if both
  medians fall by at least 10% on both paths at each size, and
  the scheduling, recovery and report tests pass. Keep all rows.

This measures the CPU and elapsed cost of **one scheduling pass**
on the Mac. It cannot establish the cost during play or explain
the loss of training throughput on the RTX machine.

## Measurements

At 30 members, one poll took about 26 ms with the change and
293 ms before it. Both paths read the manifest 30 times, down
from 468. At 29 members the count fell from 452 to 29. In each
case the parent still acquired the lock, validated the stored
schedule and made the registration durable for every member.

The table shows the median of six observations per build, path
and size. Times are milliseconds. The last column uses elapsed time.

| Members | Scheduling | Elapsed before | Elapsed after | CPU before | CPU after | Time saved |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 29 | Serial | 270.55 | 24.63 | 270.54 | 24.63 | 90.90% |
| 29 | Worker pool | 276.28 | 25.31 | 276.08 | 25.28 | 90.84% |
| 30 | Serial | 292.99 | 26.04 | 292.98 | 26.04 | 91.11% |
| 30 | Worker pool | 292.66 | 25.97 | 292.43 | 25.97 | 91.13% |

On an Apple M3 Pro with CPython 3.12.10, the [four blocks](watch-poll.json)
ran in the order `8d7dfc5ad843`, `44ee63d7a72a`,
`44ee63d7a72a`, `8d7dfc5ad843`. Only the evaluator and the
store changed in the measured packages. Each block used a fresh
interpreter. At each size and on each path we checked the first
and repeat callbacks before timing. The 29-member samples continue
with the report already acknowledged. The 30-member samples
start with an empty set of completed members and a fresh callback.

The parent kept every manifest byte unchanged and played zero
pairs. Elapsed and CPU medians fell by over 90% in all four cases.
This meets the local criterion. The change reuses a registration
read only within the current call. The next call reads the manifest
again. [Tests](../../tests/test_eval_store.py) cover incomplete
files, unacknowledged completions, later completions, a changed
schedule and an interrupted sync. The [watch tests](../../tests/test_eval_orchestrator.py)
check both scheduling paths.
