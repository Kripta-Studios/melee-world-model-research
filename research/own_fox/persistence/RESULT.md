# Causal persistence adapter — result

The frozen train-only selector improves complete-controller accuracy on the
fixed panel24 from **73.7622%** (copy the previous controller) to **73.8843%**.
That is 200 additional correct complete controllers in 163,840 identical
samples (+0.1221 percentage points). The single validation pass reused seeds
0..19 and all 20 target hashes exactly match the earlier BC1000 report.

The selected train-only threshold is `tau=3.253882884979248`. It accepts a new
greedy controller only when its causal joint log-probability exceeds that of
the current controller by at least `tau`. On validation it predicts a change
on 2.5708% of frames and correctly handles 1,234 of 42,988 real changes
(2.8706%). Unfiltered causal BC gets 55.8160% globally and 14.7646% on changes;
its complete-controller figures exactly reproduce the historical BC1000
comparator. Copying scores zero on changes by definition.

The adapter was fitted on 24 fixed train batches only (196,608 targets; 72,915
non-persistence candidates), took 13.687 seconds on CPU, and added a 2.6 KB
JSON artifact to the unchanged 4,137,397-byte checkpoint. Batched CPU evidence
measured 11,046 samples/s for the two causal paths plus the historical
teacher-forced comparator; the selector itself cost a median 128 ns/sample.
This batch throughput is not a single-frame Dolphin latency claim.

`runtime_adapter.py` implements the same rule over `Policy.step`-style one-token
inputs and RoPE caches, so it can execute in game without Faynt. Integrating it
requires the game caller to pass the quantized controller actually sent on the
previous frame. No Dolphin game block was run here; this result is offline.

**Closed-loop warning:** the subsequent Mac simulator diagnostic found that the
adapter repeated one controller for all 1,800 active frames in every paired
seed (zero transitions and zero traveled distance). It is mechanically
executable, but must not be enabled in game in its present form. See
`SIMULATOR_RESULT.md`; the small offline accuracy gain does not clear this gate.

Artifacts: `adapter.json` (promoted because it beat persistence), `result.json`
(one-shot evidence), `PREREG.md`, and executable/tested source. No holdout/test
data, portable-GPU evaluation, RunPod, publication, or git operation was used.

