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
