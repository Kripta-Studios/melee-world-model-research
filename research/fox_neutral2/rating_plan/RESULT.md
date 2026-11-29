# Local rating overlay result

This is a repository-local Bradley–Terry MAP overlay. It does not modify or claim a result on the public leaderboard.

## Result

The preregistered primary overlay uses the three eligible prior Dolphin games, 29 eligible newly assigned Faynt games, and all four Phillip GM games (36 local edges total). It reconstructs all 70 public ratings exactly after rounding and places `neutral2` first locally:

- `neutral2`: 3427.857 Elo
- highest incumbent (`faynt`): 3252.497 Elo
- delta: +175.360 Elo
- 95% bootstrap interval: [+63.060, +309.271]
- 95% Laplace interval: [+41.952, +308.767]

The Faynt campaign assigned all 32 prespecified rows, but only 29 produced eligible completed games. The strict N32 confirmatory strength gate therefore failed. The local overlay follows its separate frozen rating preregistration and fits only eligible games.

Treating the three excluded assigned Faynt rows as losses gives a point delta of +124.751 Elo and treating all three as wins gives +195.495 Elo; both point scenarios remain local rank 1. These are identification scenarios, not replacements for the primary fit.

The 29 eligible Faynt games contain 15 unique exact trajectories (12–3). Giving each unique trajectory one vote still gives point rank 1 and a +101.667 Elo delta, but its conservative 95% interval [−69.444, +264.095] crosses zero. Consequently, the primary result is not robust confirmatory evidence under trajectory clustering.

## Evidence and reproduction

The sole public rating input for Faynt is `faynt32_rating_manifest.json` (SHA-256 `9b5ec90a63877e3208b2f57b8528fc5b6120caa42f3ff3883ff5fbf9d2306313`). Its provenance certifies exact field/replay-hash equivalence to the private scored source manifest SHA-256 `f16a38b8d791d041c989ee3a56c86e4ee8a4460255a65016c45eb75e3cb765e0` and the published replay manifest SHA-256 `bd9e821ac3ebf6c5b3809bb5bbbd699a3b80cee9c139fb4dcb1454fc0c536e91`. Raw manifests containing private paths are not part of the checkout.

From the repository root:

```powershell
python research/fox_neutral2/rating_plan/fit_manifest.py research/fox_neutral2/rating_plan/faynt32_rating_manifest.json research/fox_neutral2/official_phillip_gm4/manifest.json --out research/fox_neutral2/rating_plan/local_rating_result.json
python research/fox_neutral2/rating_plan/verify_final_result.py research/fox_neutral2/rating_plan/local_rating_result.json research/fox_neutral2/rating_plan/faynt32_rating_manifest.json research/fox_neutral2/official_phillip_gm4/manifest.json --out research/fox_neutral2/rating_plan/local_rating_verification.json
```

The independent verifier reports `PASS`, checks the 70/70 base reconstruction, primary point fit and rank, the three-exclusion identification extremes, and the exact-trajectory sensitivity. The machine-readable outputs are `local_rating_result.json` and `local_rating_verification.json`.
