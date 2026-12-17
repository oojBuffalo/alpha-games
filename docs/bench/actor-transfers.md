# Self-play inference while evaluation is active

## Decision to test

[All seven comparisons on separate cores](evaluation-service.md#paired-training-comparisons)
lost more than 5% of training throughput. The smallest loss was 21.54%.
The observer counted similar CPU time on the training side in both arms.
It could not separate making inputs, issuing a forward and waiting for
results. Profile those costs and test a shorter path through CUDA. Keep
the training rate with evaluation off as a separate result. Slowing that
baseline would defeat the purpose of the comparison.

The [last optimization](actor-plane-input.md) converts repeated planes
once per leaf and constructs the remaining planes in their original
order. Keep that path as the control. The [byte representation](frozen-input.md)
is already available on adapters that can encode observations exactly.

## Time the overlap

Use the [measured service build](https://github.com/oojBuffalo/alpha-games/commit/4c144565486f466ec4ee7d60be9ea3e77c2e50e5)
on the 16 GB RTX 4060 Ti. Restore the [16-game state](amp-eval-restore.json)
with four actors and a shared learner on CPUs 0–7. Use the third M5
member, two evaluation workers on CPUs 8–11, twelve concurrent pairs
per worker, one Torch thread and 512 simulations. Start evaluation after
150 new training games. Keep the actors running through the last pair.
Repeat the same 84 evaluation games in isolation. Require the same
42 pair records in both calls and in the ordinary control.

Record host times around each actor call, network entry, network return
and final read. On the evaluator record graph submission and reply
times. Distinguish work on the calling thread from elapsed time.
These intervals include Python operations and waiting. They cannot
attribute time to a CUDA kernel or measure device utilization. Compare
the middle of the overlap with a minute on each side. Exclude the two
seconds next to each transition. Use these sections for diagnosis only.
All timing and tracing hooks stay outside the normal launch path.

## Check transfers before changing an actor

Use the two October checkpoints and versions 0–3 from the corrected M5
run. Verify their hashes first. For each model, walk 256 nonterminal
full-board positions using uniform choices and seed 4096. Reset on a
terminal state. Compare the current CUDA autocast evaluators with these
experiments.

- Pack all per-row legal coordinates together, gather only legal logits
  and return the values and logits in one read. Try ordinary and pinned
  buffers.
- Compare exact byte planes converted per leaf or joined before conversion.
- Test a captured forward at each power of two between 1 and 64. Try
  conversion on the host and device. Also capture transfers and a sparse
  gather with fixed space for up to 1,024 action IDs per row. Compare
  default and blocking completion events.

For every width from 1 through 64, then 96, 128, 256 and selected repeat
widths, check the mover's value and every legal logit in action order.
Include repeated positions. Check the scalar evaluator separately on
every state. Every comparison requires exact floating-point agreement.
Use rotating timing order on warmed evaluators. Measure scalar reads
and batches of 1, 32 and 64. The individual timings guide the choice of
whole-game experiments. They cannot establish a training pass.

For each candidate, play four games on each checkpoint. Use run seed
4096, actors 0–3, game index 0 for the first two actors and 31 for the
other two. Match the control on every inference, every root visit and
action value, the move sequence, final score, search counts, storage
decisions and complete training samples. Repeat with the installed code
before treating a diagnostic as a supported implementation.

## Bounds on a change

Keep one model version throughout each game. Preserve CUDA autocast in
both actor evaluators and count the original roots and leaves. A graph
must be private to its model and run exactly the requested number of
rows in order. Extra slots in a sparse gather can repeat a legal ID
only when their results are discarded. Do not pad the network batch.
No neural result, visit, or tree is reusable. Keep the original fallback
for unsupported inputs. Preserve the separate FP32 evaluation policy,
the learner, D1–D12 and the publication schedule.

A change to the actor path requires a fresh [batch sweep](m5-leaf-batch.md)
and independent M5 acceptance before promotion. Recheck the measured
publication cadence, evaluation sizing, the [paired training comparison](m5_5-runbook.md)
and capacity under contention on the intended build. The 5% training
limit and complete scoring requirement remain in force.
