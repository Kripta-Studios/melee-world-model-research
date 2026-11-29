# Low-opening trajectory distillation: support audit

Status: **NO-TRAIN / insufficient opening-level support** (2026-11-29).

The intended label is narrow: after the first opening made by our Fox while
the rival is below 70%, predict which *own* macro sequence reaches the rival's
next stock loss before our next stock loss. This is disjoint from
`offline_conversion`, whose gate starts at rival >=70% and own >=80%. Seeds
906000--907007 are reserved by that work and were not used here.

## What is verified

`python -m research.fox_contact.low_opening_distill.audit` reads exactly the 29
manifests frozen by path and manifest SHA-256 in `audit.py`, checks every replay
member against its recorded SHA-256, and writes `support_audit.json`. Later
manifests are intentionally ignored. The frozen inventory has 64 manifest
entries but 62 distinct replay hashes: two losing Human pair entries are also
listed by `students_and_contact_02`. Deduplication therefore yields 12 wins and
50 losses (versus 12 wins and 52 losses by entry), with no conflicting outcome
labels and no integrity errors. Outcomes are
not exchangeable:

- CPU9: 44 games / 11 wins.
- Base aliases combined: 17 games / 1 win.
- Arena aliases combined: 3 games / 0 wins.
- Battlefield: 44 / 8; Final Destination: 20 / 4.
- P1: 32 / 7; P2: 32 / 5.
- The 12 wins are spread over only six arms; 18 other named arms have no win.
- Only one exact `(arm, opponent, stage, port)` cell contains both a win and
  a loss, so a terminal-label classifier can mostly identify agent/rival rather
  than a useful macro transition.

These are terminal game outcomes, not first-opening conversions. Therefore it
would be invalid to turn winning action-state traces into positive examples and
matched whole-game defeats into negatives: stage, rival and policy identity
remain confounded, and the manifest does not say whether the first low-percent
opening took the stock.

## Pending collection contract (not launched)

A future local paired collector should freeze one parent policy and run equal
prefixes for baseline and candidate, balanced across port and stage. At every
decision it should log only causal public state and our own behavior:

- game/seed, parent hash, opponent identity, stage and port;
- frame, both percents/stocks/positions/actions, our executor busy state;
- chosen own macro ID, previous macro ID, and whether the choice differs from
  parent;
- first own damage opening on each rival stock and rival percent immediately
  before it;
- whether that rival stock falls before ours, frames and damage to each stock
  boundary.

Training rows would include only openings below 70%, require at least two
distinct candidate macro sequences in the same matched context, and split by
seed before any sequence selection. Evaluation must report conversion return
against the unchanged parent, coverage and interventions per game; a win alone
must not promote the model. Opponent controller inputs, Faynt weights and
post-opening future state are excluded from features.

No collector, training job or Dolphin match was started due to the close order.
