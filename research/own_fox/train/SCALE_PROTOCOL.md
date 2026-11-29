# Continuation gate (recorded before MPS probe)

The 1,000-step release remains immutable. A separate continuation may extend it
by 4,300 optimizer steps, for 5,300 total and approximately 43.4 million sampled
frame examples (`5,300 × 32 × 256`), close to one nominal pass over the 43.0
million training-perspective frames.

Before moving the 4.2 GB dataset, run a 60-step representative forward/backward
probe on the Mac MPS backend with the exact released model, batch 32, context
256, FP32 AdamW, ignoring the first 10 warm-up steps. Continue on Mac only if:

- loss and gradients remain finite;
- measured throughput is at least 8,000 frame examples/s (projected continuation
  at most 74 minutes, excluding validation and transfer);
- no MPS allocation/fallback error occurs.

The probe uses synthetic ABI-valid batches only to measure compute; it is not a
training result and its weights are discarded. If it fails the gate, do not
reserve cloud automatically: provide a Linux/CUDA payload pinned to the public
step-1000 hash and the train/24-val view. Any continuation is a new artifact and
must never overwrite `weights/step1000.pt`.
