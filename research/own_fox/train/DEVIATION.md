# Deviation D1 — expanded exploratory run

Recorded 2026-11-29 after optimizer launch but before the first reported
training point (the upstream log was still empty).

The frozen protocol specified 128 train games and 24 validation games. The
active run instead uses the subsequently authorised expanded corpus: all 2,199
train games and all 333 validation games (two Fox perspectives per replay:
4,398/666). The technical random initialization used 200,000 frames sampled
exclusively from those 4,398 training perspectives. It did not read validation,
test, holdout, or evaluation data for normalization or stick centres.

This run is exploratory and must not be described as the preregistered 128/24
pilot. `baseline_step0.json` was written before optimizer step 1 but sampled the
expanded 333-game validation cohort. For the requested paired comparison, the
preserved, hash-bound `random_init.pt` and final checkpoint will additionally be
evaluated on a view containing all expanded training rows and exactly the same
24 validation replay IDs frozen by the pilot selection (48 perspectives). The
same batch seeds and target hashes must match between step 0 and final.

The expanded dataset is
`D:/melee-data/own_fox/stock_full_v1/dataset` locally. Public projections must
replace this and every user-specific path with canonical relative identifiers.
