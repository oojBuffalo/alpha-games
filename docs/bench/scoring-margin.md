# Time left after scoring with 16-bit legal IDs

Will the [smaller uploads](scoring-uploads.md) leave 30 seconds
for setup and reporting at member 30? Test the three-turn queue
with the [fixed 720 games](scoring-workers.md#can-a-single-queue-keep-up-with-the-last-member)
and the two four-actor recordings. Require both recordings to
leave that margin on the faster publication clock at the original
game CPU cost. Track the change in simulated actor rate alongside
it. A working estimate above 5% is grounds for concern. Only the
paired training runs can measure the production limit.

## Plan

1. Reconstruct the three ordered two-slot traces for three turns
   per submission from the [recorded events](scoring-traffic.json).
   Keep every CPU gap, width, slot wait and eager call. Reproduce
   all 15 existing totals for these traces, including the matched
   actor controls, before changing any costs. Count every scoring
   group and request, and account for every nanosecond of device
   time as scoring, actor service or idle.
2. Keep the [actor service times](training-replay-costs.json)
   unchanged. Use the [transfer experiment](training-transfers.json)
   for **both** the original scoring layout and 16-bit IDs. Use the
   two-slot median for each padded width. Before each submission
   add the [measured host preparation](scoring-uploads.json) for
   that layout. Charge the full eight-row median even for a partial
   group. The original traces charge zero for this step.
3. Run both arrival order and actor priority. Match the completed
   calls of each actor to a fresh solo replay. Report one minus the
   ratio of summed solo durations to summed concurrent durations.
   Use the same [two publication clocks](transfer-pace.json) and
   allowances of 0, 30 and 60 seconds as the earlier study.
4. Under actor priority change one assumption at a time for both
   layouts. Halve and double game CPU time, remove and double the
   preparation charge, then use the low and high service times
   at every width. These are sensitivity checks. They do not
   define confidence intervals. Repeat the comparison with
   compact planes and IDs at the original costs to check whether
   two slots hide the extra preparation time.
5. Verify every new row with the previous independent queue
   implementation. Keep the inputs, order and timings fixed for
   that check. Report the smallest margin across both recordings
   and keep unfavorable cases.

This model serializes device work without preemption. Fixed
replies and an unchanged dispatch order isolate timing effects.
The host and device costs come from different machines. The
model omits the learner, process scheduling, actual overlap on
the device and reporting. It cannot certify scoring capacity,
training loss or live lag. Keep all worker settings unchanged.

## Results for 720 games

With 16-bit IDs and actor priority, **3.01 seconds** remained
on the tighter recording at the 676.97-second interval. That
misses the 30-second allowance by 26.99 seconds. On the
700.13-second clock the same case left 26.18 seconds. Arrival
order gave scoring more time at the cost of over 8% simulated
actor rate loss. Keep M5.5 on hold.

These [34 cases](scoring-margin.json) all used the same
3,742,798 requests across 470,169 submissions. The two recordings
appear in their original order. The last two columns give the
smaller time left across them before reserving setup and reports.
All times are seconds.

| Layout | Order | Time 1 | Time 2 | Actor loss 1 | Actor loss 2 | Left at 676.97 | Left at 700.13 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Arrival | 669.32 | 677.33 | 9.33% | 9.82% | −0.36 | 22.80 |
| Original | Actors first | 695.54 | 706.72 | 2.70% | 2.85% | −29.75 | −6.58 |
| 16-bit IDs | Arrival | 639.20 | 647.04 | 8.66% | 9.13% | 29.92 | 53.09 |
| 16-bit IDs | Actors first | 663.32 | 673.96 | 2.52% | 2.66% | 3.01 | 26.18 |
| IDs and compact planes | Actors first | 659.53 | 670.46 | 2.48% | 2.62% | 6.51 | 29.67 |

The original scoring graphs used 438.46 seconds in this
calibration. Narrow IDs reduced that to 414.36 seconds. On
recording 2 with actor priority, adding 241.11 seconds of actor
service and 18.48 seconds idle gives 673.96 seconds before
rounding. Packing the planes as well saved another 3.50 seconds
on that recording. Two slots can hide some preparation work here,
but the difference is small relative to the uncertainty in the
[hardware controls](scoring-workers.md#time-available-at-member-30).
Keep the narrow IDs alone as the first hardware comparison.

### Sensitivity under actor priority

The table shows the smaller remaining time at the 676.97-second
interval. Each row changes one assumption from the median case.

| Change | Original, s | 16-bit IDs, s |
| --- | ---: | ---: |
| None | −29.75 | 3.01 |
| Half game CPU time | −9.90 | 26.75 |
| Double game CPU time | −168.97 | −144.81 |
| No host preparation | −27.99 | 5.07 |
| Double host preparation | −32.37 | 0.07 |
| Low device time | −27.10 | 3.38 |
| High device time | −36.02 | 0.26 |

The control replay matched 15 prior rows and 2,259,079 actor
calls. We used a heap to schedule the new cases and checked each
against the prior implementation, including service clipped at
the end of scoring and the solo timings for all matched calls.
The JSON uses nanoseconds for durations with an `_ns` suffix.
`us`, `lo` and `hi` select the median, low and high service
time from the transfer experiment. Round the resulting times
to integer nanoseconds. The host multiplier scales the full
eight-row preparation cost before rounding.

The [Mac watch](parallel-reports.md#results-across-all-30-checkpoints)
measures a different machine. Its elapsed time is separate from
these margins. Measure the complete report and concurrent game
rate on the same hardware as the paired training check.

### How much faster must the scoring calls get?

With narrow IDs, 467,358 of 470,169 submissions use the graph
padded to eight rows. Vary only its service time, starting at
883,928 ns. Subtract 0 through 160 µs in steps of 10 µs. Keep
the smaller widths, two slots, 35,146 ns of preparation, actor
priority, game timings and both actor streams fixed. Require
the zero-change case to reproduce every original field. Check
each row with both replay implementations. Confirm that total
scoring service falls by exactly the number of eight-row graph
calls times the per-call reduction.

For each clock and allowance of 0, 30 and 60 seconds, find the
first tested reduction that leaves this much time in both
recordings with at most 5% simulated actor rate loss. Show the
preceding grid point as well. Keep every trial and allow for
a missing crossing or a reversal. This is a sizing calculation
for the next device test. It makes no assumption that a faster
graph exists.

### Tested service times

At the 676.97-second interval, **833.928 µs** was the first
tested service time that left 30 seconds in both recordings.
It is 50 µs below the two-slot narrow-ID median. A 60-second
allowance required a 100 µs reduction on this grid. The slower
publication clock changes both answers substantially.

The [34 simulated cases](scoring-target.json) use the same
rounding as the preceding study. Each time left is the smaller
of the two margins. Actor loss is the larger of the two losses
at the first qualifying grid point. Times in the two service
columns are per padded group of eight.

| Clock | Allowance, s | Previous, µs | Left, s | First qualifying, µs | Left, s | Actor loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Actor | 0 | — | — | 883.928 | 3.01 | 2.66% |
| Actor | 30 | 843.928 | 28.27 | 833.928 | 34.29 | 2.45% |
| Actor | 60 | 793.928 | 58.64 | 783.928 | 64.23 | 2.29% |
| Observer | 0 | — | — | 883.928 | 26.18 | 2.66% |
| Observer | 30 | 883.928 | 26.18 | 873.928 | 32.20 | 2.62% |
| Observer | 60 | 833.928 | 57.46 | 823.928 | 63.07 | 2.43% |

Both schedulers reproduced the original zero-change rows.
Every faster point after a crossing also cleared its allowance.
For the 50 µs reduction, scoring service fell by 23.37 seconds
and elapsed time on recording 2 fell by 31.28 seconds. Ending
the replay earlier also changed the number of actor calls and
the idle time. The calculation compares the same calls within
each case using a separate actor-only replay.

The digits identify inputs to a deterministic replay. The grid
cannot resolve an exact threshold on the device. On an eligible
host, retain the [full-group hardware controls](scoring-workers.md#time-available-at-member-30)
and check actual service times under load. Measure training loss
and sustained concurrent scoring with the same execution settings
before considering a launch.
