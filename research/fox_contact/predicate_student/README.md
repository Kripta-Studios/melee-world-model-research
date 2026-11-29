# Predicate student

An independently trained, interpretable CART policy distilled from the frozen
Duelist v4 teacher.  Its 55 inputs are observable causal predicates (action
phase, actionability, hitstun, geometry, edge/platform state, facing, relative
velocity and invulnerability); teacher decisions and logits are never inputs.

The runtime class is `PredicateStudentPolicy` in `policy.py`.  It inherits the
unchanged Duelist `setup`/`step` path, including `Executor(reflexes=True)`, and
only replaces `decide`.  `game/run_game.py --policy predicate_student` is the
Dolphin entry point.

## Offline evidence

- Validation: 45,942 rows, accuracy 0.98339, macro recall 0.97766.
- Fresh-seed replica (seed 73201; threshold seed 73202): 42,000 rows,
  accuracy 0.97502, macro recall 0.96279.
- Fresh gap-boundary accuracy is 0.93250. Recovery and ledge recall are 1.0000
  and 0.99799 respectively in the fresh replica.
- 17,854 frames from four losing student games are included as DAgger training
  data. Their 0.93648 score in `shadow_result.json` is training readback, not
  held-out evidence.
- Class 2 (`approach`, 7 frames) is absent from the fresh teacher labels; the
  verifier reports this explicitly and checks the other 15 classes.

The move from the initial 1,024-leaf fit to the final boundary-weighted fit
raised fresh accuracy from 0.97271 to 0.97502, fresh macro recall from 0.95997
to 0.96279, and gap-boundary accuracy from 0.93150 to 0.93250.  Exact contact,
ledge and recovery fixtures also pass.

## Reproduce

Set `PYTHONPATH` to include the repository and
`sources/mateo19182__melee-llm`, then run:

```text
python -m research.fox_contact.predicate_student.verify
python -m pytest research/fox_contact/predicate_student/test_policy.py -q
```

`freeze.json` pins the teacher, model, dataset, predictions, reports, runtime
and common runner. In the first fresh paired Dolphin block
(`dolphin_result.json`), both real Duelist v4 and the student beat CPU9 1-0 and
dealt first damage. The student nevertheless ended at 156.92%, versus 31.96%
for the teacher. In a second FD/P2 block, both again won 1-0; the student ended
at 0% and teacher at 178.85%. Thus the 2/2 matched outcomes support executable
fidelity, while heterogeneous damage prevents a strength or safety improvement
claim. In the paired frozen-Base benchmark, teacher lost 0-2 and student lost
0-3; the student dealt 58.63 less damage and received 21.90 more. The promotion
gate is therefore NO-GO and no Arena run was attempted. The two replay binaries
and replay-derived metrics are published in `game/replays/predicate_base_fd`.
