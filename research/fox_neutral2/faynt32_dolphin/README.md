# neutral2 vs Faynt — Dolphin N32

This prospective local campaign assigned all 32 frozen BF/FD × P1/P2 rows. Twenty-nine games completed and three
hit the official 25-minute external process limit. Timed-out rows were retained with `score: null` and were not
replayed. The strict N32 confirmation gate is therefore **not passed**.

## Result and independence

- Eligible record: **24–5–0** (82.76%), with **+1.862 stocks per eligible game**.
- Exact per-frame trajectory fingerprints reduce the 29 games to **15 unique trajectories**. Giving each exact
  trajectory one vote yields **12–3** (80.0%); the largest clone group has seven games.
- Policy seed was the frozen implicit default `0`. Slippi recorded 28 unique game RNG values and one duplicated
  RNG pair, but distinct RNG values did not prevent exact trajectory clones.
- `KO/TIME` is computed only from the 29 complete raw replays: all 24 candidate wins ended by normal `GAME`
  termination (KO/game end), and none used the in-game `TIME` tiebreak. This does **not** mean the campaign had no
  timeouts: three assigned processes hit the external 25-minute limit and are technical exclusions.

The public rating input and sensitivity analysis are:

- [sanitized rating manifest](../rating_plan/faynt32_rating_manifest.json) — SHA-256
  `9b5ec90a63877e3208b2f57b8528fc5b6120caa42f3ff3883ff5fbf9d2306313`
- [local rating result](../rating_plan/local_rating_result.json)
- [trajectory sensitivity](../rating_plan/trajectory_sensitivity.json) — SHA-256
  `78a8771a19460ed73f663aa371ac9055592cb79147bad42d1d1d3438fe3e4434`

The eligible-game overlay gives point rank 1 at Elo 3427.9 (delta +175.4), but it does not override the failed
strict-N32 gate. The post-hoc trajectory-weighted overlay also has point rank 1 at Elo 3359.2 (delta +101.7), while
its conservative 95% delta interval crosses zero (−69.4 to +264.1). The rating result SHA-256 is
`d1414e1c440767b43208c343f975b3531724523fb4e61262fd2a8c47e8e64173`.

## Replays and attempt audit

- [public replay manifest](../replays/manifest.json) — SHA-256
  `bd9e821ac3ebf6c5b3809bb5bbbd699a3b80cee9c139fb4dcb1454fc0c536e91`
- [29 complete Slippi replays](../replays/neutral2_vs_faynt_n32_dolphin.zip) — SHA-256
  `f6a92f3c6960aa6cbbbba218b8e6377822b5268cb3bff5a2a6e8c39c1ffc46cb`
- [portable 137-attempt audit](attempts_portable.json) — SHA-256
  `a7b5c899ed61af774c4417d879d31d652267b51e44dfcf4b6a6641f28aa82258`

The attempt audit contains only game ID, attempt number, return code, technical type, outcome existence and wall
time. It records 105 startup failures without replay, 29 complete games and three external-timeout partial replays;
it contains no command lines or local paths.

## Frozen source and execution notes

The untouched local raw manifests remain outside the repository for audit:

- base raw SHA-256 `88449efe9975b5c6ccb69ba0f4bf64320f85a912eb215508e5d2ca7dc15503f1`
- scored raw SHA-256 `f16a38b8d791d041c989ee3a56c86e4ee8a4460255a65016c45eb75e3cb765e0`

The public sanitized manifest certifies equivalence to the scored raw source. Runtime pins, schedule, acceptance
rules and exclusions were frozen in [prereg.json](prereg.json) and the numbered protocol amendments. Games used
CPU inference with one thread per bot, fixed ports 52100–52131, frozen core sets 8–15, `nice 15`, and a 1,500-second
process limit. After host training caused degraded throughput, new launches were paused; an outcome-independent
CPU control improved from 62.98 ms to 5.50 ms median before the remaining rows resumed serially. No completed or
timed-out evaluable game was rerolled.
