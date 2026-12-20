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
