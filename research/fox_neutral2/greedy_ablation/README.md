# Contextual `neutral2` versus always-greedy

This frozen, paired Mac CPU simulator ablation asks whether the confirmed
`neutral2` result is merely the benefit of decoding Faynt's controller head
greedily, or whether the contextual selector matters. Both experimental arms
used the same Faynt Arena checkpoint and played the same frozen temperature-1
Faynt control on the same seeds, raw orientations, stages and candidate ports.
This is exploratory simulator evidence, not Elo, tuning, or Dolphin evidence.

## Result

| Arm versus Faynt T=1 | W-L-D | Score | Stocks/game | TIME | Greedy use |
|---|---:|---:|---:|---:|---:|
| Contextual `neutral2` | 11-5-0 | 0.6875 | +0.9375 | 4 | 3,704 / 339,322 frames (1.0916%) |
| Greedy every frame | 0-16-0 | 0.0000 | -3.4375 | 1 | 205,754 / 205,754 frames (100%) |

On the 16 exactly matched game blocks, `neutral2 - greedyall` was **+0.6875
score/game** (two-sided t 95% interval `[+0.4324, +0.9426]`) and **+4.375
stocks/game** (`[+3.3663, +5.3837]`). `neutral2` did better on 11 blocks,
tied the greedy outcome on five, and was worse on none. Always-greedy lost all
four BF/FD x P1/P2 cells and both raw orientations.

The 16 blocks use eight unique game seeds twice, once per raw orientation. The
preregistered analysis treated orientation-specific matches as blocks. A
clearly labelled post-run conservative sensitivity instead clusters by the
eight seeds: score difference `+0.6875`, 95% interval `[+0.3046, +1.0704]`;
stock difference `+4.375`, interval `[+2.9663, +5.7837]`. The conclusion is
unchanged, but this sensitivity is not the preregistered primary.

## What the idea improves

The useful mechanism is **not global greedy decoding**. Both arms compute the
same temperature-1 proposal and same-hidden-state greedy proposal after one
backbone/cache step. Always-greedy discards the sampled controller on every
active frame. `neutral2` uses greedy only when the player is grounded, below
100%, centrally positioned, both players are above the lower vertical bound,
the proposals differ, confidences are finite, and greedy has at least a 2-nat
joint log-probability advantage.

In these `neutral2` games:

- 65.6928% of frames had identical sampled and greedy proposals;
- 32.5870% were outside the permitted context;
- 0.6286% were eligible disagreements below the confidence threshold; and
- only 1.0916% were actual greedy overrides.

Thus the improvement supported by this ablation is selective correction of a
small set of low-confidence T=1 decisions while preserving Faynt's sampled
policy almost everywhere else. Applying the individually most likely
controller output at every frame destroyed the temporal behavior of the policy
in this cohort, despite using the same trained weights.

## Design and limitations

The preregistration was hashed and copied to the private runtime before results
existed. Seeds 16800-16807 were new, each arm played 16 games (eight candidate
raw A and eight raw B), and every arm had four games in every BF/FD x P1/P2
cell. The four batches ran sequentially in frozen interleaved order with four
CPU threads; no partial result was inspected and no game was retried.

The always-greedy adapter is deliberately experimental code, not a published
Faynt spec. Its exact source is retained and hashed. N=16 games but only eight
unique seeds is small; paired t intervals are descriptive and bounded outcomes
are not normally distributed. Match trajectories diverge after the first
different action, and the shorter greedy games explain its smaller raw frame
denominator. TIME counts also favor neither arm mechanically: `neutral2` had
four and greedyall one. Results establish neither official strength nor
generalization to Dolphin, other characters, checkpoints, or opponents.

## Reproduction

The raw batches, logs and selector telemetry are in `raw/`. Recompute the
frozen analysis and the labelled seed-cluster sensitivity with:

```sh
python research/fox_neutral2/greedy_ablation/analyze.py \
  research/fox_neutral2/greedy_ablation/raw \
  --out research/fox_neutral2/greedy_ablation/result.json
python research/fox_neutral2/greedy_ablation/cluster_sensitivity.py \
  research/fox_neutral2/greedy_ablation/result.json \
  --out research/fox_neutral2/greedy_ablation/cluster_sensitivity.json
```

`runtime_attestation.json` pins the preregistration, effective private code,
checkpoint, core, shared-runtime non-use, raw outputs and revisions.

