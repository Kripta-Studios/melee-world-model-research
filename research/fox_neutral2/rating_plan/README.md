# Local Bradley–Terry rating plan for `neutral2`

This directory is a read-only planning and local-evaluation overlay. It does
not submit games or mutate `melee.m19182.dev`. Any final Elo produced here is a
repository-local conditional estimate, not an official leaderboard rating.

## Pinned public base

The already distributed `research/landscape_2611/leaderboard_snapshot.json` is
the public `/api/bench` payload used here. `snapshot_certificate.json` records
semantic equality with the current fetch, its original raw-response hash, and
the distributed/canonical hashes. It pins 4,082 rated games, 70 players,
`cpu:9 = 1500`, and leader `faynt = 3403`
(370–0). `analyze_plan.py` reconstructs every graph edge from the symmetric
opponent records and independently reimplements the pinned official
Bradley–Terry MAP equations: Gaussian prior SD 2 in log-strength, draw = half
win. It reproduces the rounded rating of **all 70/70 players exactly**; the
largest unrounded discrepancy from a published integer is 0.493 Elo.

No upstream source file is redistributed here. `results.json` records the
upstream revision, immutable raw URLs and SHA-256 values needed to fetch and
verify the official implementation.

## Hypothetical planning results

These are scenarios, not observed results:

- Against Faynt alone, 8–0 yields local rank 1 after refit but only 3390 versus
  the old frozen 3403. Nine–zero yields 3414. With losses, the old-3403
  thresholds are 11–1, 14–2, 20–4, 26–6, and 37–11 at 12, 16, 24, 32, and 48
  games respectively.
- The automatic public scheduler treats an 8–0 pairing as decided, so 9–0 is
  not a natural automatic-scheduler plan.
- Eight wins each over Faynt plus the next four listed high nodes (40–0 total)
  just exceeds the old score at 3403.1. This illustrates the strong MAP prior
  shrinkage for a new entrant; it is not a realistic expected record.
- The actually commissioned prospective block is 32 new Faynt games and four
  Phillip-GM games. Including the preregistered eligible prior Faynt record
  2–1, point-estimate rank 1 requires at least 18–14 against new Faynt if the
  Phillip block is 4–0; 19–13 if 3–1; 20–12 if 2–2; 21–11 if 1–3; or 22–10 if
  0–4. None of those minimum rank-1 records exceeds the obsolete 3403 number,
  because the same new direct evidence refits Faynt downward. See
  `cohort_frontier.json`.

## Frozen final evaluation

`evaluation_prereg.json` was frozen before the new outcomes. The primary local
overlay is the public graph plus all eligible new Dolphin games plus the three
eligible prior Faynt games (2–1). Prior `bf_p1` is excluded because its wall
time was 1,756.44 s, above the predeclared 1,500 s ceiling. The sensitivity
uses new games only. Both report point Elo/rank and the Elo difference from the
highest incumbent with 300-replicate game bootstrap and Laplace 95% intervals,
plus a conservative envelope. A secondary Monte Carlo precision check repeats
the bootstrap with 1,000 replicates without changing the preregistered
300-replicate primary interval. Faynt32 requires an explicit numeric score for
every completed game: 0, 0.5, or 1; an implicit false win flag can never turn a
draw into a loss. Every loss and exclusion is retained in the report.

The Faynt32 confirmatory gate and the rating overlay are deliberately separate.
The former fails when fewer than all 32 assigned rows are valid. The frozen
rating overlay estimates from eligible games and preserves technical failures
as unscored exclusions. It additionally reports identification bounds obtained
by assigning every excluded Faynt row a loss versus assigning every one a win;
these bounds are descriptive sensitivities and never replace the primary fit.

After the new manifest exists:

```powershell
python research/fox_neutral2/rating_plan/fit_manifest.py `
  research/fox_neutral2/faynt32_dolphin/manifest.json `
  path/to/phillip_gm4_manifest.json `
  --out research/fox_neutral2/rating_plan/local_rating_result.json
```

The manifests together must contain exactly 32 Faynt games and four Phillip-GM
games. Known pinned schemas infer their opponent; a generic manifest must carry
`opponent` per game. See `new_results_manifest.example.json` for the per-game
fields. `local_overlay.py` remains a lighter generic calculator for other
real-result JSONL files. Neither tool has a publication code path.

After fitting, `verify_final_result.py` independently reloads the pinned graph,
both new manifests and the prior manifest, reapplies eligibility, and checks
the primary game count, Elo, highest incumbent, delta and point rank against
the saved report.
