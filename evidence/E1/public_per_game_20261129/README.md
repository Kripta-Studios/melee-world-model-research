# E1 sanitized per-game reproduction tables

These public tables reproduce the paired deltas and bootstrap intervals for the
three E1 BC/representation contrasts:

- `windows_500_per_game.csv`: three valid Windows arms, seed 0, 500 steps;
- `mac_500_per_game.csv`: three valid Mac arms, seed 0, 500 steps;
- `mac_multiseed_per_game.csv`: scratch/full-finetune, seeds 1--3, 2,000 steps.

They contain only aggregate evaluation metrics (`n`, accuracy and NLL) for the
three controller heads and two registered regimes. They contain no replay bytes,
datasets, paths, usernames, filenames, tags or raw replay identifiers. No holdout
or independent-test observations are included.

`pair_id` is a deterministic shared pseudonym:

```text
game_ + first 16 hex characters of
SHA256("Kripta-Studios/E1/public-pair-id/v1\0" || original_internal_id)
```

This is a stable pseudonym for pairing, not a claim of formal anonymity against
an adversary who already possesses a candidate replay corpus. `pair_index` retains
the original registered ordering (0--23), which is required for bit-for-bit
reproduction of the finite seeded bootstrap draws. The same pseudonym and index
refer to the same validation game across all three tables.

## Offline reproduction

From the root of a clean repository clone with NumPy installed:

```bash
python evidence/E1/public_per_game_20261129/reproduce.py \
  --out evidence/E1/public_per_game_20261129/reproduced_summary.json
```

The command recomputes all means, paired deltas, 10,000-replicate IC95 intervals
and multiseed replay-cluster statistics. It then requires exact Python numeric
equality against the analytic sections of all three existing `result.json` files.
Success prints:

```text
EXACT_MATCH: 3/3 reference result.json files
```

The multiseed interval averages the three seed deltas within each game before
bootstrapping the 24 games; it never treats 72 seed/game rows as independent.

`prepare_tables.py` documents the deterministic extraction and sanitization step.
Its three source-root arguments are intentionally supplied at runtime and no
private machine paths are embedded in this directory.
