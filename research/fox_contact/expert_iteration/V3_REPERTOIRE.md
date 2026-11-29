# Expert Iteration v3 repertoire

This is a weight-free action ABI, not a teacher or policy. Search receives a public `float32[22]`
observation, chooses one enum value, and `v3_repertoire.emit` writes the native melee-sim controller struct.
It does not modify the v1/v2 pilots.

Options are the stable `Macro` enum: `NOOP`, `JUMP_PULSE`, `DRIFT_INWARD`, `UP_B`, `LEDGE_EXIT`, `SHINE`, `BAIR`, and `FINISHER`.
Recovery options point to stage centre; attacks orient relative to the opponent. Each option has a fixed
4–12 frame horizon, emitted by the stateful `Executor`.

The feature order is exported as `FEATURE_NAMES`, with normalization fixed in `features_v3`. Inputs cover
position, relative geometry, velocity, facing, grounded/offstage state, jumps, action/state phase, and stage
edge geometry. No future frame, hidden rival state, demonstration, or learned weight is consumed.

`test_v3_repertoire.py` checks native dtype emission, directional invariants, pulses, and distinct attack
signatures. `v3_native_trace.json` is a macOS arm64 native-simulator trace: 7/8 options realized their
observable movement/action. `LEDGE_EXIT` is explicitly **not validated** because the harness did not reach a
real ledge-hang root; it must remain masked from search until a same-root ledge trace succeeds. Success is
reported per option, not inferred from the controller command alone. The trace SHA-256 is
`6545150bbd9228540d839cd88b4864bbd88474785b26c3c3e5d50f0fc5ee74c8`.
