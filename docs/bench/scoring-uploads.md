# Filling the scoring graph on the host

The [device measurements](training-interference.md#transfer-size)
gave a median of 935.5 microseconds per replay with eight rows
and two slots. Narrowing the legal indices gave 883.9. Sending
only the two occupancy planes and a byte per constant plane as
well gave 875.3. The last difference leaves only 8.6 microseconds
per group to cover extra work on the host in a serial calculation.

Test that extra work outside the package. Compare the
[existing graph](../../core/eval_inference.py), 16-bit indices
alone and 16-bit indices with smaller observations. Keep the wire
format, game adapter, action order, CPU validation, full FP32
replies and training graphs unchanged. Restrict the test to the
full 46-plane board and its 17,836-way policy. Validate the signed
32-bit indices against that policy before any conversion.

## Exactness checks

Read 392 occupancy bytes unchanged. Each of the next 44 planes
must contain 196 copies of a single byte. Check every byte before
discarding repetitions. Stop the experiment if any row fails.
Reconstruct every plane before the network call. Only the input
to the device may differ. Require the same legal gather indices,
including padding, at widths 1, 2, 4 and 8 in both slots.

- Use the same 512 positions as the [transfer check](scoring-workers.md#timing-and-adoption).
  Include every group size and a partial final group. Check the
  decoded observations and legal IDs against the unmodified input
  independently. Exercise the 1,024-action limit, malformed messages
  and single-byte changes at every position.
- Use real FP32 inference on the Mac at the corresponding widths.
  Require identical logits, values and padded readbacks at each width.
  Cross-width agreement on the GPU still needs a separate check.
- Replay all [14 fixed matchups](scoring-workers.md#cpu-time-for-fixed-games)
  with the full messages and compare every observation and legal ID,
  the request count and the mirrored records.

## Host cost

On the same 512 positions, time decoding and preparing exactly
eight rows at a time. Cycle through all 64 groups. Alternate slots
and use each of the six orders of the three layouts once. Use
one warmup pass and time 24 passes per layout and order. Include
all validation and padding. Record median process CPU time per
group, excluding device copies, graph execution and reply handling.
Report the time and bytes separately. A comparison with earlier
GPU timings is a planning estimate across hosts.

Keep every variant out of the installed worker. Any follow-up on
the RTX 4060 Ti must pass the checkpoint, graph and game checks
in the [worker comparison](scoring-workers.md#timing-and-adoption)
before measuring play. Keep the M5.5 hold in place.

## Results on the Mac

The [recorded measurements](scoring-uploads.json) use the
[worker under test](https://github.com/oojBuffalo/alpha-games/commit/ae85b01415720fa64dc51c99c610c8e260f29ed6)
on an Apple M3 Pro with CPython 3.12.10, PyTorch 2.9.0 and one
thread. The two timing columns come from separate experiments.
The CPU column covers preparation in unpinned memory. The last
column shows the earlier RTX 4060 Ti replay, which used pinned
buffers that were already filled. All layouts return 32,800 bytes
for a group of eight.

| Layout | Upload bytes | CPU µs/group | GPU replay µs/group |
| --- | ---: | ---: | ---: |
| Original | 104,896 | 34.52 | 935.5 |
| 16-bit IDs | 88,512 | 35.15 | 883.9 |
| 16-bit IDs and compact planes | 19,872 | 56.60 | 875.3 |

Each of six trials per layout covered 1,536 groups after warmup.
Preparing 16-bit IDs raised the median CPU cost by 0.62 µs per
group. The device replay saved 51.56 µs. Packing and checking the
planes as well added 21.46 µs of CPU time for another 8.59 µs saved
on the device. The extra CPU time ranged from 20.43 to 23.30 µs
across the six orders. Differences use the unrounded measurements.

Test narrow IDs alone first on the RTX machine. The smaller plane
upload does not cover this implementation's extra CPU work in the
serial estimate. Overlap between slots and the different CPUs
could change that comparison. Neither timing gives a live game
rate or a training slowdown.

The [member 30 queue replay](scoring-margin.md) combines both sets
of costs with actor traffic. It checks the time left for setup
and reporting on each clock without changing the worker.

### Input and reply checks

Use the worker's decoder on the original request. For the smaller
observation, copy the first 392 bytes and take every 196th byte
of the rest. Expand those 44 bytes again and compare with the
entire remaining input before accepting the shorter row. Expand
the prepared input independently for the CPU forward. Compare IDs
against the original legal list padded with its first element.
Duplicate the last row to fill the graph.

The walk covered 512 positions and 122,030 legal actions. Each of
the two untrained D5 networks used 92 groups and 56 padding rows.
At the same widths all three layouts gave identical bytes for each
network's 10,130,848 policy logits, 568 values, 581,632 gather
indices, padded replies and replies returned to the caller.

Changing one byte at each of the 8,624 constant-plane positions
caused rejection. Changes at all 392 occupancy positions survived
the round trip. Constant planes accepted every possible byte value.
Six malformed packets and five invalid indices failed before launch.
Rows with 1 and 1,024 actions fit. A row with 1,025 was ineligible
for the grouped path.

The [fixed games](move-regions.json) produced 134,198 requests and
26,969,528 legal IDs. The longest list had 926 actions. Reconstructing
all 1,318,478,270 original request bytes gave the same stream
digest. Replies, requests per matchup and all 14 mirrored records
matched. These games used fixed replies, separate from the two
network checks above.
