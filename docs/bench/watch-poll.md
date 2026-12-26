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
