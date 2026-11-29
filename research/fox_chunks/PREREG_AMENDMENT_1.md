# Pre-training clarification 1

Recorded after freezing the preregistration and random initialization, but
before the first optimizer step in either arm. No metric or training result had
been observed.

1. The estimand is the complete `chunk targets + causal commitment adapter`
   package against `next-control targets + per-frame replanning`; it does not
   isolate loss design from deployment commitment.
2. Simulator side swap means both candidate sides for every one of the eight
   seeds (16 cells per arm), with the same seed, stage, root construction and
   frozen greedy next-control opponent checkpoint in matched cells. The
   opponent is the final newly trained `next_control` checkpoint, pinned by
   SHA-256 before simulator execution.
3. Each run records a cumulative SHA-256 over the ordered sampled train-window
   identities and the ordered fixed validation-window identities. Matching
   hashes, initial-state digest, parameter count, optimizer/scheduler settings,
   steps and target counts are hard parity requirements. Torch and MPS RNG are
   reset to the frozen seed in each independent arm process.
4. Pilot24 validation is reused and all its results are descriptive. The final
   checkpoint is still update 1,000; validation cannot select it.
5. Causal tests additionally perturb an unobserved future while retaining the
   same observation history and require identical action/event output. Event
   reasons and realized block lengths are reported because action-state
   discontinuities may shorten many plans.

