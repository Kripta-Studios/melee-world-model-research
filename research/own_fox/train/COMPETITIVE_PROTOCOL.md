# Competitive D=0 continuation (frozen before launch)

The step-1000 policy lost all four CPU9 cells 0–4 and also lost its Arena
games. Offline imitation gains therefore did not establish play strength. This
last local continuation transfers only from our own sanitized step-5300 policy
(`c8ba4815…`), whose lineage began from random weights and has no external
weights or teacher checkpoint.

- Same 4×128 RoPE policy and complete physical-controller ABI.
- All 2,199 train replays; exactly the frozen 24 validation replays; no test.
- Delay fixed at D=0, matching the local league deployment.
- Training games sampled uniformly, then a valid frame window uniformly inside
  the selected game. This prevents long games from dominating the already
  limited Fox corpus and increases replay/stage/opponent-context diversity.
- Seed 2, batch 32, context 256, FP32 MPS AdamW, LR 5e-5 cosine.
- Maximum 20,000 additional steps; validation every 2,500 on fixed seeds 0..19
  with `rank=UNKNOWN`, `win=None`, D=0. Minimum run 15,000 steps.
- Select the checkpoint with minimum fixed validation loss. After 15,000 steps,
  stop if two consecutive validations exceed the best loss by more than 3%.
  Stop immediately on non-finite loss.
- The new artifact is a candidate only. Gameplay promotion requires the
  separately coordinated same-cell comparison; step1000 and step5300 remain
  immutable.

## Amendment C1 — deployment conditioning

The first implementation attempt copied game metadata but omitted upstream
`COND_DROP`, so train tokens always used real rank/win while validation and
deployment use `UNKNOWN`/`None`. It logged training through continuation step
12,750; its last selected checkpoint was the 12,500 validation point (SHA-256
`eb66a4f1…`). It was then interrupted and is ineligible for selection or
gameplay. No artifact from that attempt is promoted.

Before the clean relaunch, the sampler is amended to fix every training token
to `rank=UNKNOWN` (index 0) and `win=None` (index 2), exactly matching the
already frozen validation and deployment condition. The relaunch starts again
from immutable step5300, uses a new output directory, and keeps every other
bound above unchanged.

