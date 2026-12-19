# Training time during grouped evaluation

The [search investigation](evaluation-search.md) found a cost in the
training processes as well as in the GPU wait. In the first trace,
playing and publishing a game took 1.750 seconds before evaluation,
2.281 during evaluation and 1.776 afterwards. Time outside the actor
inference calls rose from 0.959 to 1.210 seconds and returned to
0.973 seconds. Waiting for the graph cannot by itself explain that
change.

Keep the [paired test](transfer-preflight.md#matched-execution) and
[capacity requirement](transfer-preflight.md#capacity) separate from
the diagnostics below. Keep the four actors, learner, single RTX 4060
Ti, weights, scoring protocol and D1–D12. Preserve every measured
breach. None of the following probes can qualify a production launch.

## Check the actor workload

Compare the instrumented 42-pair call at three workers with an
independent training restore on the same build with scoring off.
Use the same training snapshot, four actors, batch 32, learner, CPU
assignment and instrumentation. Allow at least 800 more training
games in the concurrent run. Finish enough games in the separate run
to cover the selected windows.

For each training game wholly inside one of the three registered
windows, match the actor ID and game index to the training-only run.
Check its model version, replay shard, search counters and the ordered
widths and types of network calls. Report coverage and any differences.
Keep the original windows and the full training logs. Compare the
elapsed time and CPU time inside and outside the inference functions.
The CPU time reported for the whole game includes time the process
spends polling the device.

## Isolate CPU contention

Run four copies of the same deterministic search workload on logical CPUs
0–7 with fixed replies, no CUDA and no learner. Use 128 simulations and batches
of up to 32 on four fixed positions. Check every root digest. Use
the same workload on the other cores to test what can change when
there is no competing GPU work.

Let the scheduler choose among CPUs 0–7, then compare with one thread
on each of 0, 2, 4 and 6. For each assignment use no other search, CPU
8, CPUs 8 and 9, CPUs 8 and 10, CPUs 8 through 10, and CPUs 8 through
11. Shuffle the twelve cases with seed 271828 and repeat in reverse
order. Calibrate the repetition count once to about 1.5 seconds. Keep
every process busy until all four measured workers finish. Use the
same count and measure both elapsed and process CPU time. The guest
CPU topology describes the assignment the application can request.

## Isolate GPU scheduling

Keep both the scoring and actor models alive for all replays. Check
the packed legal outputs against individual FP32 calls for scoring
and the same batch under autocast for actors. Verify the final bytes
again after timing. Compare one transfer in flight with two slots
and both event modes. Use five sets of 192 replays and report the
median. Discard the timing if any output changes.

Use the middle 12 seconds of each 44-second window without scoring
to replay the four actors' submission order and gaps through a single
process. Keep direct calls at their original duration without charging
their GPU cost. Reuse fixed inputs for kernel timing only. Supply
independent scoring calls at the rate implied by 412,177 requests per
84 games and 672 games per 676.97 seconds. Test full groups of eight
and the observed group mix. Compare serial submissions with separate
streams and priorities. Reverse the case order for the second window.

Check whether moving fewer bytes is worth testing in complete games.
On the same inputs, independently test packing in-range legal IDs into
16 bits, transmitting each constant plane once, and transferring FP16
actor results only if the tensors already have that dtype. Keep scores
in FP32 throughout. Require the same readback at both ends of each
trial. Use five sets of 128 replays per case. These checks omit live
encoding, search, process handoff, learner work and report fitting.
