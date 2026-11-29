# Own-Fox contact selector

This directory contains the executed CPU-only state+action contact experiment
and the arena-ready raw-Slippi adapter.  It uses the frozen 512-root v2 archive
from `research/fox_e1_firsthit/v2`: four fit seeds and four disjoint evaluation
seeds, four exact same-root BC candidates per root.

## Result

On the 173 evaluation roots with at least one decisive branch, the selector
chose `own_first` on **67/173 (38.7%)**, versus **60/173 (34.7%)** for candidate
zero (the BC log-probability prior).  On the identical roots and candidate
outcomes it improved ten roots, worsened three, and tied 160: paired net **+7**.
This is a useful offline signal, not evidence of game strength.  The previously
reported latent no-dynamics control remains stronger at 74/173, so this result
does not overturn that comparison.

Only four evaluation seeds generated the 256 roots, so roots are clustered and
must not be treated as 256 independent games. Among the 13 discordant roots,
10 favour the selector and three favour the prior; the two-sided exact sign
test is **p = 0.0923**. This does not support a confirmatory superiority claim.

The model is an ExtraTrees utility regressor (`own_first=1`,
`received_first=-1`, `tie=-0.25`, `no_event=0`). Hyperparameters were fixed in
code and the intervention threshold was selected using leave-one-fit-seed-out
predictions only. The evaluation seeds were not used for fitting or threshold
selection. `result.json` records every tried threshold and both arms.

## Causal correction and sequence distribution

The v2 archive stores branch-reactive rival commands after candidate frame one.
Those are future counterfactual information and are excluded. Both training and
live inference persist the last observed rival pad across the four candidate
frames. A unit test proves that modifying later stored rival commands leaves
the feature vector byte-identical.

There are 88 unique own sequences in the fit half. However, every stored
four-frame own sequence repeats one action four times because the v2 generator
committed its first beam action. The policy therefore makes no learned-combo
claim. At runtime it ranks the live policy's top four actions and commits the
selected action for four frames.

## Arena ABI

```python
from research.fox_contact.selector.dolphin_adapter import ContactDolphinPolicy

p = ContactDolphinPolicy(
    "research/fox_contact/selector/selector.joblib",
    port=1,
    opponent_port=2,
    device="cpu",
    threads=1,
)
controller_dict_or_none = p.act(game_state)
```

The packed result has `main`, `c`, `l`, `r`, and `buttons`, matching
`melee_llm.bots.agent.apply_controller`. The adapter consumes the exact raw
Slippi `RawFrames` ABI used by the base checkpoint. It uses the selector only
inside 30 position units, deterministic inward approach outside that range,
and a causal jump/Fire-Fox recovery when beyond the stage edge or below zero.
The approach and recovery layers are engineering fallbacks, not learned or
validated by the v2 contact experiment.

The training artifact records its original Windows checkpoint path for
lineage. In a relocated/WSL checkout the adapter falls back to the repo-relative
`research/own_fox/train/weights/step25300.pt` and verifies its SHA-256 before
loading; it never accepts a different checkpoint silently.

`dolphin_adapter_v4.py` was evaluated against its matched prior on Final Destination. The
completed BF/P1 game used the frozen v3 adapter. V4 changes one behaviour: when
the rival has at least 60%, is within 12 units, vulnerable, and our Fox is
grounded/actionable, it pulses C-up for one frame followed by one neutral
release frame (24-frame cooldown). It exposes `telemetry()` and uses the
output-identical one-thread selector. Reranking is additionally gated to frames
where neither player is in hitstun/hitlag, preserving candidate-zero timing in
forced defensive/exchange states. `dolphin_adapter_v4_prior.py` is the matched
executor control: same approach, recovery, finisher, commit and telemetry, but
always chooses candidate zero.

`dolphin_adapter_v5.py` expands the matched finisher after v4 produced only
five pulses: at 55% and within 18 units it selects ground up-smash, edgeward
forward-smash, jump/up-air, or airborne up-air from current relative height,
groundedness and stage position. Every sequence has explicit button release,
aborts if Fox enters hitstun, and reports per-type trigger/completion counters.
`dolphin_adapter_v5_prior.py` shares the entire executor and differs only by
always selecting BC candidate zero.

## Dolphin result

The v3 development game lost 0–4 to CPU9 on Battlefield/P1 and dealt 79.76
damage. The matched v4 development pair on FD/P2/seed 61600 lost 0–3 in both
arms and took one stock in both. The selector changed 339/1,169 contact
decisions and dealt 155.26 damage versus 59.16 for the candidate-zero control
(+96.10), but stock margin and outcome were identical. The prior's rival stock
loss had no preceding recorded damage (an unassisted-death proxy), whereas the
selector's did not; this is favourable but not proof of a caused conversion.
Both arms received the
first hit, had no inferred unassisted deaths, and emitted no invalid controller
values. This is descriptive `n=1` evidence of behavioural activity, not a win-
rate claim; the CPU9 decision is **NO-GO**. Exact sanitized metrics and hashes
of the private raw receipts are in `dolphin_result.json`; common replay
packaging is owned by the game lane.

V5 increased finisher coverage to 12 triggers (five up-smashes, two forward-
smashes, one jump/up-air and four airborne up-airs); nine macros completed and
three safely aborted on hitstun. In the matched FD/P2/seed 61700 pair, selector
lost 0–3 after 9,451 frames and dealt 164.10 replay-parser damage; the identical
candidate-zero executor lost 0–4 after 6,906 frames and dealt 36.76. Deltas
were +127.34 damage, +1 stock and +2,545 frames, with 353 actual reranker
changes. This is a favourable single development pair, but both arms lost, so
the decision remains **NO-GO CPU9** with no Faynt/Base escalation or strength
claim.

## Reproduction

```powershell
py -3 -m unittest research.fox_contact.selector.test_selector -v
py -3 research\fox_contact\selector\train.py `
  --v2 research\fox_e1_firsthit\v2 `
  --checkpoint research\own_fox\train\weights\step25300.pt `
  --out research\fox_contact\selector
```

`predictions.jsonl` stores, for every evaluation root, the seed, four labels,
four BC log-probabilities, four learned scores, and both selected candidates.
`verify.py` recomputes the 10-better/3-worse paired result from that file.

Pinned hashes for the executed artifact are in `result.json`. No cloud service,
sealed test data, git mutation, or external write was used.
