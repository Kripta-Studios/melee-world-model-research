# V2 valid-history bridge dataset

The original registered BC mirror produced no eligible roots before any branch
outcome existed. The append-only amendment therefore uses a frozen reactive
approach/jab script from match start and branches only when the naturally
reached players are 2–30 position units apart. Every root carries the exact preceding 16 native slot
observations and the 16 native seven-field controller rows that generated the
trajectory. No history is repeated, teleported or imputed.

The four BC candidates are exact same-root branches. They commit for four
frames; the rival reacts to every hypothetical trajectory, and both sides use
the frozen reactive continuation thereafter. `dataset.npz` is the bridge input;
`rows.jsonl` contains one outcome record per candidate.

## Final coverage and integrity

The accepted replacement has 512 roots (64 for each of four fit and four
evaluation seeds) and 2,048 candidate rows. All 512 16-frame histories are byte
distinct: 256 fit, 256 evaluation, and zero cross-split overlap. Native
checkpoint restoration had zero failures. Outcomes are 552 own-first, 537
received-first, 44 ties and 915 no-events. The earlier deterministic cohort is
preserved under `invalid_duplicate_history_v1/` and is explicitly excluded.

`dataset.npz` SHA-256 is
`681630a839620d27b37e24051a08d099e1b1a469035e533e678aa553c17709e0`.
Run `python research/fox_e1_firsthit/v2/verify.py` to check schema, exact history
uniqueness, split isolation, row alignment, outcomes and executed-code hashes.
