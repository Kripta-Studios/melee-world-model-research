# Contextual conversion selector versus Faynt Arena

## Verdict

**NO-GO for stock conversion.** Entry and safe exit were frozen from
`approach_q`; only a follow-up at <=20 units with Faynt at >=55%, near the
edge, or observably vulnerable was varied. Training covered usmash, shine,
bair, uair and edge-bair plus an unchanged backbone on fresh natural roots.
No Faynt action was used as a learning label.

Training used 36 games (six arms, three seeds, both ports, BF/FD) at 3,600
frames. All non-backbone cells reached the trigger (30/30 games, 262 total
attempts). One shine-arm game took a stock, but not within the registered
90-frame conversion window, so it is not evidence for the finisher.

Fresh evaluation used four new seeds, both ports and both stages: eight paired
games per arm. Conversion-Q covered 8/8 games and fired 58 times, but took zero
stocks, identical to the backbone. Its counterattack cost was 499.66 total,
8.61 per trigger. It dealt less damage (56.0 versus 67.11), although its
trajectory received less total damage (1,082.46 versus 2,049.60). The latter
is descriptive trajectory divergence, not successful conversion.

`policy.json` and `adapter.py` are mechanically deployable on top of frozen
Approach-Q, but the zero-stock result prohibits promotion. `verify.py` pins
fresh seeds, coverage, result/model hashes and absence of opponent action
labels.
