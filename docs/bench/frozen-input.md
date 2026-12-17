# Compact inputs for frozen evaluation

A frozen CUDA worker can turn integer planes into FP32 inputs without
converting thousands of individual Python numbers. The standard
`Game.encode_state` still defines every observation. An adapter may
supply the identical unsigned values as one contiguous byte array in
channel, row, column order. The default declines this fast path.
A game with signed or fractional inputs uses the standard conversion.
Keep training, self-play, CPU evaluation, checkpoint identity, legal
actions and the neural network unchanged.

## Validation before timing

1. Compare every byte to the ordinary nested planes. Include the full
   and micro boards, an instance without the monomino, both movers,
   forced skips, terminal states, flags and transformed boards. Compare
   with the independent cell-grid representation. Check short and
   oversized buffers and fallback adapters.
2. Load both frozen October checkpoints on the RTX 4060 Ti. Compare
   values and ordered raw legal logits to the existing FP32 path on
   50 uniform-walk positions per checkpoint, seed 4096, and on a
   restricted opening. At indices 0, 10 and 20 compare fresh searches
   with 512 simulations under both prior modes. Require exact actions,
   visits and action values. Repeat the groups in alternating order.
3. Replay the 13 [reference pairs](frozen-cuda-replay.json) at the
   original seeds. Require the 731 actions and all outcomes to agree.
   Measure the input conversion separately from complete games.
   Local conversion times alone say nothing about concurrent training.

Hold the new execution out of production until it passes the sizing and
paired tests in [the preflight protocol](m5_5-runbook.md). Earlier
measurements belong to their respective builds.
