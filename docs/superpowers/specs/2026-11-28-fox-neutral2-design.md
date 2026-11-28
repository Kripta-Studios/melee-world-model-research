# Fox `neutral2` exploratory policy design

## Intent

Resume the Fox strength search after the rejected `risk1` confirmation and the
inconclusive recovery selector with a distinct, reversible policy intervention.
The experiment asks whether low-confidence sampling in ordinary neutral is a
useful failure mode, not whether an edge/recovery rule helps.

## Constraints

- Reuse the Mac CPU Faynt hook; do not edit the pinned upstream checkout.
- Do not use the laptop GPU or paid cloud.
- Preserve code, preregistration, raw results, telemetry and analysis separately.
- Run a smoke test, then one bounded exploratory cohort of 12--24 games with new
  seeds and balanced stage, candidate port and raw A/B order.
- Treat the result as exploratory regardless of outcome.

## Approaches

1. **Contextual temperature only.** Cheap, but changes the sampling distribution
   without an explicit per-frame confidence comparison.
2. **Two proposals plus model-confidence estimator (`neutral2`, selected).** Keep
   Faynt's temperature-1 sample as proposal A, decode proposal B greedily from the
   same hidden state, and compare their autoregressive joint log probabilities.
   This directly targets low-confidence samples and advances the backbone/cache
   only once.
3. **Two proposals plus learned world-model value.** Potentially stronger, but
   would mix a new estimator and a new policy before either is calibrated.

## Policy

`neutral2` is eligible only when Fox is grounded, below 100%, within `|x| < 45`
and both players are above the blast-zone floor (`y >= -5`). It chooses the greedy
proposal only when it differs from the temperature-1 sample and its joint
autoregressive log probability exceeds the sample's by at least 2.0 nats.
Otherwise it passes the original sample through unchanged. It reads only the
current parsed state and current model outputs. It never touches future state,
edge/recovery-specific logic, cache evolution, buttons by hand, or the opponent's
internals.

## Evaluation

Run a balanced 4-game smoke, then 16 exploratory games on Battlefield and Final
Destination. Use four games in every candidate-stage × candidate-port cell and
alternate raw A/B order in 4-game blocks. Record selection reasons, scores,
stocks, timeouts, runtime and exact seeds. No promotion claim is permitted from
this cohort.

