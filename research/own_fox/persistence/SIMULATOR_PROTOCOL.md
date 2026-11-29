# Frozen descriptive closed-loop diagnostic

Frozen before the simulator run on 2026-11-29. This is a cheap loop-stability
diagnostic, not another validation or a strength claim. It does not change the
offline-selected adapter or threshold.

- Environment: native `melee-sim-light` through `meleebot.rl.env.SelfPlay` on
  the Mac CPU, two threads, no Dolphin and no replay data.
- Arms: deterministic causal greedy BC versus the frozen persistence adapter,
  paired against the same deterministic greedy frozen-BC Fox opponent.
- Seeds/stages: search pilot seeds 4026112901..4026112904, alternating
  Battlefield and Final Destination; maximum 1,800 simulator frames.
- Adapter: `tau=3.253882884979248`, and its previous-controller input is exactly
  the controller it emitted on the preceding simulator step.
- Descriptive outputs: unique complete controllers, transition frequency,
  longest repeated-controller run, traveled distance, final displacement,
  stock/damage proxy, and paired final-position/damage drift by seed.
- No tuning, acceptance gate, significance test, or Dolphin inference follows
  from this diagnostic.

