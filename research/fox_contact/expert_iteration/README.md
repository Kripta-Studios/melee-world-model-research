# Macro Expert Iteration

This directory contains a local, native-simulator pilot of depth-limited Expert
Iteration. It is deliberately narrower than AlphaZero: search is root PUCT over
seven four-frame macros, uses a two-macro (eight native-step) horizon and a
learned truncated leaf value, and episodes stop at the first stock or at 900
frames. `terminal=game` therefore means a horizon truncation, not a completed
game.

## Pilot v1 (exploratory)

Two completed learn/search cycles used development seeds 91100--91103. Cycle 1
trained on 682 positions and cycle 2 on the accumulated/new 1,342 positions.
The untouched final seeds were 93100 and 93101, evaluated from both candidate
sides. Each search decision used 16 expansions, depth 2 and four frames per
macro: 128 native simulator steps. Policy-only used no search.

Final first-stock outcomes were:

| arm | wins | losses | truncations | mean stock margin | native search steps |
|---|---:|---:|---:|---:|---:|
| final policy, no search | 0 | 4 | 0 | -1.00 | 0 |
| uniform-prior search | 0 | 3 | 1 | -0.75 | 65,664 |
| learned-prior search | 3 | 1 | 0 | +0.50 | 51,712 |

The guided arm beat the uniform arm on candidate value in all four paired
seed/side observations, but `N=4` is tiny (two-sided exact sign p=0.125).
Moreover, v1 applied the selected search mode to **both** players. Consequently
the apparent 3/4 result does not isolate candidate search, while the directly
executed learned policy regressed to 0/4. The scientific verdict is exploratory
only: no promotion to Dolphin and no claim that Expert Iteration improved the
policy.

`pilot_isolated.py` is the preregistered follow-up. It applies search only to the
candidate, holds the opponent to the same frozen initial own-policy interface
in every arm, uses a common learned depth-1 rollout so a uniform root prior no
longer degenerates to macro index zero, accumulates replay over three cycles,
and reserves twelve new final seeds.

## Isolated control v2 (completed)

The control ran three cycles, eight new development games per cycle, with an
accumulated replay buffer of 2,764, 5,558 and 8,326 examples. Generation held
about 287--290 examples/s and the complete run took 154.42 seconds. Final
evaluation used twelve untouched seeds (94400--94411), both candidate sides,
against the same policy-only frozen initial own network in every arm:

| candidate arm | first-stock W | first-stock L | truncations | mean value | search steps |
|---|---:|---:|---:|---:|---:|
| initial policy | 8 | 12 | 4 | -0.176 | 0 |
| learned policy | 8 | 11 | 5 | -0.141 | 0 |
| uniform root prior | 10 | 8 | 6 | +0.109 | 483,840 |
| learned root prior | 6 | 12 | 6 | -0.232 | 488,320 |

The direct learned policy tied the initial policy on wins and did not establish
progression. With an isolated frozen opponent, the learned search prior was
worse than the uniform prior (6 versus 10 first-stock wins). Search totals differ
slightly because episodes have different lengths; every individual search
decision has exactly the same 128-native-step budget. This is a clear **NO-GO**
for scaling v2 or sending it to Dolphin. It also explains why the unisolated v1
3/4 signal must not be promoted.

The next implementation step is v3, not a larger v2 sweep. Its independent
public-state ABI and eight-macro repertoire live in `v3_repertoire.py`. It adds
orientation, velocity, grounded/offstage state, jumps, action identity/frame
and stage geometry without importing teacher weights or action labels. A v3
run must first report search-target quality versus a uniform prior on shared
roots, use a uniform probability floor for exploration, and demonstrate direct
policy progression before any scaling or Dolphin evaluation.

## v3 action/phase pilot

The native trace realized 7/8 repertoire entries. `LEDGE_EXIT` remains masked:
the harness could not obtain a real ledge-hang root, so its emission is not yet
validated. The two-cycle pilot used the remaining seven actions, all 22 public
features, a 10% uniform prior floor, isolated frozen own-policy opponent and
candidate-only search. It produced 173 then 216 new examples (389 replay total).

Shared-root, equal-budget target quality versus a uniform root prior was flat to
worse in cycle 1 (0 better / 3 equal / 1 worse, mean delta -0.0125) and weakly
positive in cycle 2 (2 better / 2 equal / 0 worse, mean delta +0.055). On six
fresh direct-policy seeds, the initial network had 0W/2L/4 truncations and the
learned network 1W/2L/3 truncations. This is a capacity hint, not progression:
the sample is too small and mostly truncated. It does not pass the scaling or
Dolphin gate.

The post-hoc, same-root ablation was also unresolved. Full, no-action/phase and
geometry-only inputs all produced mean backed return 0.125 on eight roots; seven
of eight roots had zero return and all guided-minus-uniform deltas were zero.
The ablation therefore lacks reward resolution and must not be read as evidence
that action/phase features are unnecessary.

`checkpoint_result.json` separately tests search-state mechanics. Starting at
raw cursor 200 in a 256-slot ring, a 128-native-step search forced a wrap to
cursor 72. Fourteen public physical fields matched the root exactly after
rollback (max delta 0), `_pending_reset` was false, and the next wrapper step
matched an unsearched twin exactly (max delta 0). This validates the relevant
ring-wrap path for the tested state, not every hidden simulator state.

## v3 larger confirmation

After the natural same-root ledge receipt passed, the confirmation admitted all
eight actions and ran four cycles: 48 development games, 2,281 accumulated
examples, 48 diagnostic roots, and untouched blocks of 24 final target-quality
roots and 24 direct-policy seeds. Runtime was 121.17 seconds at 16 expansions.

Direct execution moved from 6W/6L/12 truncations for the initial network to
8W/4L/12 truncations for the learned network. Paired value improved on 15 roots,
tied on 5 and worsened on 4 (exact sign p=0.019), but first-stock discordances
were only 3 improvements versus 1 regression (exact McNemar p=0.625). Thus the
value signal is mainly damage/truncation-sensitive rather than confirmed stock
conversion.

An audit then found that exact uniform visit ties in the diagnostic were being
resolved by `argmax` to option zero. This did not affect training (training
samples visits), but invalidated that quality comparison. With the snapshot
frozen, two corrections used reproducible sampling from visits on new roots:

* 48 match-start roots: guided and uniform backed returns tied 48/48.
* 48 deterministic close roots (gap 23.68--26.86): guided was better on 4,
  equal on 40 and worse on 4; mean guided-minus-uniform return was -0.00245.

The action distributions were now diverse, so this is no longer an option-zero
artefact. Learned target entropy also stayed near the eight-action maximum
(2.055 versus ln(8)=2.079). The learned prior therefore did **not** prioritize
better options under a compute-matched control. Larger v3 is a **NO-GO** for
Dolphin despite the direct-policy value hint.

## Reproduction and provenance

The v1 Mac command was:

```sh
MSL_DATA_DIR=~/codex/melee-world-model-arm64-probe/msl-data \
  .venv/bin/python research/fox_contact/expert_iteration/pilot.py \
  --source ~/codex/melee-world-model-arm64-probe/melee-llm/train \
  --out ~/codex/expert-iteration-20261129/pilot16 --sims 16
```

Observed wall time was approximately 50 seconds; it was not captured with
`time`, so this is not an exact timing receipt. Runtime was macOS 27.2.1 arm64
with PyTorch 2.15.0. The final block ran automatically in the same invocation;
neither cycle diagnostics nor final results were used to adapt training.
Development, diagnostic and final seed sets are disjoint. Hashes and runtime
source receipts are in `manifest.json`; `verify.py` checks artifacts, seed
separation, paired sides/modes, snapshot hashes and per-decision search budget.

