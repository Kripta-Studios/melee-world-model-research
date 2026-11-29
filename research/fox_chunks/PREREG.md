# Preregistered own-Fox next-control versus causal chunks comparison

Frozen before either training run. This is an exploratory train/validation and
simulator comparison. It does not open the sealed E1 test cohort and does not
select a checkpoint using Dolphin.

## Question and matched arms

Can an own-Fox policy trained to emit an eight-controller causal plan improve
open-loop future-controller prediction or closed-loop simulator play over an
otherwise identical policy trained on the next controller?

Both arms start from the exact same random initialization and use the same Mac
mini, MPS FP32 backend, train and validation games, sampled windows, seed,
context, batch, optimizer, learning-rate schedule, number of updates and eight
physical-controller prediction heads. The only intended difference is the
supervised target:

- `next_control`: all eight slots learn the controller at t+1. Deployment
  replans every observed frame and consumes slot 1 only.
- `chunk_4_8`: slot h learns the controller at t+h, h=1..8. Deployment commits
  four frames in an unstable state and eight in a stable state. A committed
  plan may be interrupted only by an event visible in the current and previous
  observations: a stock change, hitstun onset, grounded/airborne transition,
  ledge capture, or action-state discontinuity. No future state or controller
  may trigger an interruption.

Both models have the same parameter count. Training uses seed 20261129, batch
32, context 128, 1,000 updates, AdamW (5e-4, betas 0.9/0.95, weight decay
0.05), gradient norm 1, and a cosine schedule down to 10% of the initial rate.
There is no early stopping or checkpoint selection: the final update is the
exported checkpoint even if a metric worsens.

## Data and evaluation

The Mac dataset is the existing own-Fox train2199/pilot24 view. Its metadata
must state `contains_test=false`, 4,398 train perspectives and 48 validation
perspectives. Frozen SHA-256: `meta.json`
`1d81dc5a21810e671a38bfb8940cb92b296fb073b27b42d94fcbb3703ae2692d`,
`games.npz` `daee08e85798db8379091bde8c0d432d1ccba7808b51f79fea884cf50c357c69`,
and `frames.bin`
`1183b9d8ce5a78ead9334801823ec12da453d75a796c493990551f5499d151d3`.
No test perspective may be read.

Offline metrics use the exact same eight fixed validation batches for both
arms: per-horizon controller NLL, per-component accuracy, exact four-component
accuracy, and eight-frame plan exactness. The common primary descriptive
metric is exact controller accuracy at h=1; the chunk-specific diagnostic is
the unweighted mean exact accuracy at h=4..8. All metrics are reported,
including negative results.

Closed-loop simulator evaluation is paired on seeds 42600..42607, alternating
Battlefield and Final Destination and swapping the candidate side. Each policy
plays the same frozen greedy next-control opponent for 1,800 active frames.
Report stock and damage differential, proxy reward, action transitions,
interruptions, realized block lengths and wall time. This is a simulator
diagnostic, not Dolphin strength. The E1 CPU is used only as an independent
post-run verifier of hashes, budget equality, result schema and causal state
machine tests; it does not train or select either arm.

## Deployment contract

The portable adapter loads either exported checkpoint on CPU, receives only
the current observation and retained past state, and emits one physical
controller. Priority is: observed causal event invalidates the remainder of a
chunk; otherwise consume the committed plan; when exhausted, replan. The
adapter exposes the event and block accounting required for audit. Checkpoint,
source, result and environment hashes are included in the final manifest.

