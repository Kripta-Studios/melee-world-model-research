# Fox causal controller chunks

This directory contains the preregistered matched comparison, real Mac MPS
training logs, both random-init-derived checkpoints, common offline metrics,
the paired closed-loop simulator diagnostic, a causal Dolphin adapter and an
independent CPU verifier. The headline result and limitations are in
`RESULT.md`.

Recompute integrity and JSON summaries without Torch:

```bash
python research/fox_chunks/verify.py
```

The prepared, not-yet-end-to-end-smoked live wrapper is
`adapter/dolphin_adapter.py::DolphinPolicyAdapter(checkpoint, arm, port,
opponent_port)`. The chunk arm
commits four frames while either player is unstable and eight otherwise;
stock change, hitstun onset, air/ground transition, ledge capture and observed
action-state discontinuity are the only early interruption causes.

