# Own-opponent population pilot — design only

Status: **not executed**. The close request arrived after implementation and
static compilation, but before either smoke or pilot launch. No match seed,
Faynt holdout, result file or Mac training compute was consumed by this lane.

## Overlap check

Existing `macro_curriculum`, `macro_rl`, `frontier_curriculum`, counter CEM and
approach-Q experiments evaluate populations of **candidate** policies. Existing
self-play work uses one frozen own snapshot or symmetric copies. None compares
training the same candidate mutations against a selected population of distinct
own opponents versus a single own copy, followed by a Base-only transfer
holdout. The exact causal question therefore has not already been tested.

## Frozen proposed comparison

`train.py` implements one native, full-game generation with two arms:

* population: a contextual adversary selector chooses separately for BF/P1,
  BF/P2, FD/P1 and FD/P2 among exact Duelist, `learned_ledge`,
  `contested_ledge` and the frozen frontier selector;
* single-copy control: every context uses exact `learned_ledge`.

Both arms start from the exact `champion.npz` parent (SHA-256
`345060...a956`) and evaluate the same four candidate weight tensors: parent
plus three shared perturbations. They receive the same count of probe games,
candidate games and maximum-frame budget. Selection uses real game KOs first,
then terminal stock margin, stocks taken and damage margin. Timeout tiebreaks
are not counted as wins.

The population probe runs all four opponents on each root and picks the worst
aggregate opponent in each stage/port context. The control repeats the exact
single copy four times per probe root solely to equalize allocated game count.
This matches the nominal maximum-frame budget, not realized wall time or native
frames: early terminal games can differ. A future execution should either
report that difference or schedule to a fixed simulated-frame budget.

Only after training, the two frozen champions would play the same fresh full
games against Faynt 10M-Base. Planned but **unopened** roots were:

* own-policy probe: 908000–908007;
* own-policy candidate training: 908100–908107;
* Base transfer holdout: 911000–911011.

These avoid the reported 900000–907000 development/evaluation ranges. Rejected
Base residual policies were deliberately excluded from the opponent population;
`learned_ledge` is the exact parent with `LedgeContextPolicy`.

## Evidence boundary

There is no result and no evidence that population training helps Base. The
runner is an unexecuted design artifact, not a trained candidate, and nothing
from this directory is eligible for Dolphin promotion.

