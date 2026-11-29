# Short PPO actor-critic pilot for own Fox macros

## Outcome

**NO-GO behaviorally.** The actor was initialized exactly from the frozen own
frontier selector and the critic was a separate 10→32→1 MLP. Six PPO updates
completed in a 76.9-second local Mac CPU run. Actor weights changed (maximum
absolute delta 0.00627), but deterministic full-game behavior on every held-out
Base and Arena cell remained bit-for-outcome identical to the frozen control.

## Training pool

The schedule alternated frozen own prior, frozen own tactical snapshot and
Faynt-10M-Base twice each. Base was 2/6 iterations; Arena was never in the
training pool. Four batched games of 1,800 frames fed each PPO update. The
reward was stock differential plus 0.01 damage differential. The actor used a
clipped PPO objective; the critic used value regression. Candidate controller
delay was zero throughout. No opponent action was a feature or training label.

During training, the two Base batches took one and two stocks respectively.
These on-pool stochastic rollouts are optimization evidence, not evaluation.

## Full-game held-out evaluation

Each frozen control and PPO policy played the same eight new BF/FD, reversed-
port cells for 3,600 active frames against each held-out opponent:

| Opponent | Policy | Stocks taken/lost | Damage dealt/taken |
| --- | --- | ---: | ---: |
| Base | frozen control | 4 / 10 | 508.91 / 1,031.71 |
| Base | PPO | 4 / 10 | 508.91 / 1,031.71 |
| Arena | frozen control | 0 / 20 | 209.56 / 2,266.11 |
| Arena | PPO | 0 / 20 | 209.56 / 2,266.11 |

The exact equality means PPO moved probabilities without changing the selected
argmax macro on this panel. This proves the batched actor-critic/PPO plumbing
and reachable-opponent schedule, but provides no strength improvement and no
reason to promote the checkpoint.

`policy.json` exports the independent actor/critic weights. `verify.py` checks
initialization identity, nonzero actor movement, pool composition, delay, all
held-out cells and the no-opponent-label contract.
