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
signatures. `v3_native_trace.json` is the original macOS arm64 trace: it realized 7/8 options but could not
reach a ledge root. The focused follow-up in `v3_ledge_validated/result.json` closes that gap without state
mutation: Fox walks naturally off Final Destination, a searched transparent up-B script reaches action 252
(`EDGE_CATCHING`) and 253 (`EDGE_HANGING`), and that exact hang checkpoint is restored for both branches.
`LEDGE_EXIT` changes immediately to ledge-jump action 262 while `NOOP` remains in 253 for all 28 observed
frames. Thus all eight options now have native evidence and the old search mask may be removed.
