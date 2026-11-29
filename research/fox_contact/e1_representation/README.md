# E1 learned representations for continuation utility

This lane does not use PUCT. It asks whether an action-conditioned learned state
representation predicts which natural 120-frame continuation is best. Roots
are balanced over BF/P0, BF/P1, FD/P0 and FD/P1. All eight first actions share
the same sampled opponent-response quantiles at a root.

The dynamics arm first learns a nominal 36-frame contrastive transition
objective, then fits reward and opponent-stock-loss heads on 120-frame outcomes.
The control has identical architecture, initialization, supervised data and
optimization but no dynamics pretraining. A frozen initial macro policy is the
third arm. The stock-loss label may include opponent SD; it is not hit or KO
attribution.

## Original pilot (superseded metrics)

The exact Mac run used 64 pretraining roots, 64 supervised roots, 32 unfiltered
natural test roots and an independent pool of 128 support-test roots. The
support rule (`max reward - min reward >= 0.05`) retained 38/128. Each test
action used eight shared response branches.

The original `pilot/result.json` top-1 and rank-correlation fields are
**superseded**. Ties received ordinal ranks and top-1 required equality with one
arbitrary representative optimum. They must not be quoted as evidence.

Its `full_games` block is also **invalid and excluded**. The environment was
created with `max_frame=1200`, then advanced by bare simulator steps for as many
as 3,600 frames without respecting the wrapper terminal. No win, timeout,
stock or value from that block is admissible.

## Tie-corrected diagnostic reanalysis

`pilot/reanalysis.json` regenerates exactly the already-opened natural and
support roots, uses average ranks for ties and counts top-1 by membership in the
set of optimal actions. It is a reanalysis, not a fresh confirmation.

Natural proxy regret was 0.01914 for dynamics, 0.01425 for no-dynamics and
0.01871 for the initial policy. Support regret was 0.07774, 0.05566 and 0.11244
respectively. Corrected optimal-set membership was 19/32 for all three natural
arms; on support it was dynamics 12/38, no-dynamics 9/38 and initial 6/38.
Despite that discrete top-1 count, dynamics had worse mean regret than the
matched no-dynamics control on both splits.

Using selected 120-frame reward alone, dynamics versus no-dynamics was 4 better
/ 25 tied / 3 worse in natural test, mean delta -0.0039160. On support it was 9
/ 21 / 8, mean delta -0.0179641. These independently checked paired means show
that dynamics pretraining did not improve continuation utility.

The dynamics target used response branch 0 only. In the original training,
24/512 targets terminated before 36 frames and substituted an earlier state.
Those censored examples were included in pretraining, so no claim of a uniform
36-frame dynamics representation is made.

## Provenance limitation

This pilot is **exploratory**. The preceding smoke used the same default ranges:
the first 8 pretraining roots, first 8 supervised roots, first 8 natural roots,
first 16 support-pool roots and first 4 invalid game roots overlap. The smoke was
inspected before the pilot ran.

`pilot/result.json` is exactly one subsequent pilot invocation; it is not a
merge or duplicate of the smoke. The exact executed source is preserved as
`run_pilot_original.py` (SHA-256 `971270...7cb6`); `run.py` is the corrected
analysis implementation. Since no dynamics-over-control signal emerged, no
candidate was frozen and no fresh confirmation seeds were consumed.

Verdict: **NO-GO** for dynamics pretraining and no Dolphin evaluation.
