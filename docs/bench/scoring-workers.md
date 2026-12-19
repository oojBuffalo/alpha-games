# CPU work between scoring requests

The [transfer measurements](training-interference.md#cpu-results) showed
a change in search speed even when the competing jobs made no GPU
calls. The next question is how much work we can remove from the
existing workers while keeping the device, CPU assignment, games,
search decisions and scoring rules fixed. Keep M5.5 on hold.

## What must agree

- During a fresh serial PUCT search, each completed descent adds
  exactly one visit to each node on its path. Check a running count
  against the actual visits at every indexed choice and after
  backup. Never retain an index into a second search. Preserve the
  lower-index tie rule, the fallback for small nodes and every
  batch with virtual losses in flight.
- Use the ordered legal reply directly when computing PUCT priors.
  Preserve the same FP32 logit order, Python arithmetic, finite
  checks and treatment of masked moves. Keep dictionary lookup for
  ordinary evaluations and mapping inputs with missing keys.
- Compare packed messages byte for byte. Keep the same 32-bit
  legal IDs, wrapping and decoding on both sides. Do not change
  the opening filter or allow a request to bypass the model.
- Keep each rollout local. If inventory updates are delayed, the
  free and legal masks must still reflect every piece immediately.
  Check the mover, skipped turns, final state, both bonuses and
  every random draw against the existing loop. Include games with
  no monomino. Compare each rank with the grid oracle.
- For all 14 matchups use a deterministic reply function on the Mac
  and one pair per matchup at S = 512. Compare the entire trees in
  both prior modes, reconstructing deferred leaves, and check all
  UCT trees and their final random states. Compare request, reply
  and record bytes with the original pool. Use fresh processes for
  the timing and tree checks.

## Timing and adoption

Start with CPU time on the same fixed games. Alternate run order
to check for startup effects. Measure costs independently and in
combination. Keep direct observations separate from estimates of
what they could save with real searches and checkpoint inference.

On the RTX 4060 Ti, use the same three-worker, eight-lane reference
as the [search investigation](evaluation-search.md#control).
Check all 42 records and every intermediate request, reply and
root decision. Use the same seeds and opening schedule. Compare
the complete uninstrumented call on 140 pairs in both orders
before claiming a speedup. Keep every valid observation.

Check GPU scheduling separately. When testing 16-bit signed
storage for legal IDs, all possible IDs must be representable and
the original validated IDs must be recovered before the gather.
Keep host messages, output precision and actor graphs unchanged.
Retain the original layout where it is required. Compare legal
scores, values and padded readbacks at every graph width. Use
the same clock, references and complete games for each timing
comparison.

A faster isolated result does not authorize production. Use the
[registered comparison](transfer-preflight.md#matched-execution)
and measure full calls during self-play on the selected build.
Check training cost, scoring time and the room for reporting at
the same setting.
