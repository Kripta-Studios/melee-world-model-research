# Contextual approach selector versus Faynt Arena

## Outcome

This line fixes the concrete Counter-v3 failure mode—never reaching close
range—without changing its recovery, defense or close punish policy. The
result is a **contact-positive but stock NO-GO**: on two fresh seeds, both
ports and two stages, Approach-Q created three genuine close openings without
taking damage on the same frame and dealt 15.82 damage. The paired ground-entry
control created zero such openings and dealt zero damage. Neither policy took
a Faynt stock. Approach-Q also took more total damage (365.82 versus 304.72),
so it is not ready for Arena promotion.

## Executed experiment

`train.py` ran 24 paired exact-simulator episodes on the local Apple Silicon
Mac: six physically distinct entry macros, two seeds, Battlefield/Final
Destination and both candidate ports. It used native frozen
Faynt-10M-Arena with its recurrent cache and the independent OWN-Fox
step25300 candidate backbone. Runtime was 5.75 seconds for 600 frames per
episode. A ridge contextual bandit fitted five state features to episodic
return. The primary term is a close hit at <=18 units without simultaneous
damage; stocks are secondary.

`evaluate.py` then used two unseen seeds, both ports and both stages for four
learned/control pairs at 1,200 frames. Runtime was 6.43 seconds. The learned
selector used ground, short-hop nair and shield-advance depending on context;
it did not collapse to one fixed macro.

A second, longer confirmation used two further unseen seeds at 3,600 frames.
Approach-Q again produced three safe-close openings versus one for ground
control, took less total damage (794.69 versus 838.97), and had the better
return (-15.95 versus -30.06). Both arms dealt some damage, but neither took a
stock. `evaluation_long.json` therefore confirms the entry signal while also
confirming the remaining conversion limit.

Faynt's controller actions, hidden states and tensors are never training
labels and are never serialized. `result.json` contains only candidate arm,
observable context aggregates and episode outcomes. The frozen rival remains
separate from the candidate.

## Deployment

`policy.json` is the compact learned model. `adapter.py::ApproachQPolicy`
wraps Counter-v3 and intercepts only far-range approach/laser/dash-dance/
retreat decisions; all close combat and recovery fall through unchanged. Pass
`policy.json` as `model_path`. This adapter is deployable for further local
testing, but the zero-stock result prohibits promotion.

`safety_prereg.json` froze the next test: a bounded shield/centre-retreat exit
after genuine contact, measured by Faynt reply damage over the following 90
frames with an 80% contact-retention gate. The exact preregistered seeds were
then executed in `safety_result.json` (eight paired games per arm, 3,600
frames). Safe exit reduced reply damage per opening from **11.27 to 7.45**
(33.8%), while safe-close openings increased from 2 to 7, so the preregistered
safety/contact gate passed. Total damage taken remained high (1,790.17 versus
1,725.33) because the candidate entered much more often, and neither arm took
a stock. This promotes the safe-exit mechanism for integration testing, not
the whole policy for Arena deployment.

Run `verify.py --root . --out verification.json` to check sample counts,
identities, code/result hashes and absence of opponent action-label fields.
