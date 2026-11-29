# Descriptive Dolphin interaction audit

This audit measures interaction telemetry in the eight already-published real
Dolphin/Slippi replays: four `neutral2` versus frozen Faynt Arena and four
`neutral2` versus Phillip GM. It launched no games, used no cloud compute, and
did no tuning or result selection.

## Short result

Values pool the two port orientations within each opponent/stage scenario.
Distance is in Melee coordinate units. “No-damage” means that neither recorded
PostFrame percent increased on that frame; it does **not** mean that neither bot
moved, attacked, shielded, or interacted in another way.

| Opponent / stage | Games (TIME) | Mean / median distance | No-damage frames | Damage events/min | Longest no-damage gap | Stocks/min candidate / opponent / combined |
|---|---:|---:|---:|---:|---:|---:|
| Faynt / BF | 2 (0) | 32.02 / 24.40 | 32,130 (99.461%) | 19.39 | 70.77 s | 0.892 / 0.446 / 1.337 |
| Faynt / FD | 2 (2) | 30.69 / 27.19 | 57,382 (99.618%) | 13.75 | 165.55 s | 0.250 / 0.312 / 0.562 |
| Phillip GM / BF | 2 (0) | 46.37 / 34.76 | 8,447 (98.992%) | 36.29 | 9.85 s | 3.376 / 0.844 / 4.220 |
| Phillip GM / FD | 2 (0) | 50.94 / 32.96 | 6,973 (98.308%) | 60.92 | 9.02 s | 4.061 / 0.000 / 4.061 |

The two Faynt FD games both reached the eight-minute TIME limit. Relative to
the two Faynt BF games, their damage-event cadence was 29.1% lower, combined KO
pace was 57.9% lower, and the longest damage-free interval was 2.34 times as
long. This is descriptive evidence that those FD timeouts contained slower
effective interaction. It is **not** evidence that the players simply stayed
farther apart: mean distance was slightly lower on FD (30.69 versus 32.02),
while median distance was slightly higher (27.19 versus 24.40) and the 90th
percentile was lower (44.47 versus 68.54).

The very high no-damage frame percentages are mechanically expected because a
hit changes percent on only a small subset of frames. Damage events/minute and
the longest gap are more interpretable here than the raw percentage alone.

## What can and cannot be said about `neutral2`

Against vanilla Faynt, the `neutral2` side took stocks twice as fast as its
opponent on BF (0.892 versus 0.446 per minute), but slightly slower on FD (0.250
versus 0.312). With only two games per stage, these are fragile observations,
not estimates of a policy effect.

All eight games contain `neutral2`; there is no matched vanilla/vanilla Dolphin
control. Stage, opponent, random trajectory, duration, and policy therefore
cannot be separated causally. Phillip GM is a different policy, not a control
for Faynt. Distance is a joint property of both players, and a percent increase
is only a damage-event proxy, not a complete interaction classifier. The audit
therefore quantifies the published trajectories but cannot establish “what
`neutral2` changes” relative to an otherwise identical Dolphin counterfactual.
The optional N32 data should be incorporated only as a separately identified,
predefined extension; it is not needed for this fixed eight-game result.

## Reproduction and integrity

Use CPython 3.10–3.13 (the pinned parser dependency did not have a CPython 3.14
PyArrow wheel in the environment used for this audit):

```sh
python -m pip install -r research/fox_neutral2/dolphin_interactions/requirements.txt
python research/fox_neutral2/dolphin_interactions/analyze.py \
  --replays research/fox_neutral2/replays \
  --out research/fox_neutral2/dolphin_interactions/result.json
```

The analyzer verifies both ZIP hashes and every member replay hash against the
published manifest before parsing. It uses gameplay frames with Slippi frame id
at least zero, Euclidean PostFrame P1–P2 position, percent increases greater
than 0.01, and observed stock decrements divided by replay duration. Exact
per-game values, metric definitions, source hashes, and unrounded scenario
aggregates are in `result.json`.
