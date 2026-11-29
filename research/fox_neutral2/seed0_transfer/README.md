# `neutral2` policy-seed-0 simulator transfer diagnostic

This is a four-game descriptive micro-test of whether the simulator advantage
of frozen `neutral2` is still visible when both Faynt policies are reloaded at
the Dolphin-default policy RNG seed 0 for every game. It is not Elo, a model
selection round, a substitute for Dolphin games, or a basis for promotion.

## Result

`neutral2` won **4/4**, for score **1.0000**, with **+3.000 stocks/game** and
no timeouts. Every balanced stage/port cell was positive:

| Cell | Candidate port | Game RNG seed | Result | Stock margin |
|---|---:|---:|---:|---:|
| Battlefield/P1 | 1 | 16600 | win | +4 |
| Battlefield/P2 | 2 | 16601 | win | +1 |
| Final Destination/P1 | 1 | 16602 | win | +3 |
| Final Destination/P2 | 2 | 16603 | win | +4 |

Across 75,013 candidate frames, the selector chose the neutral proposal on 655
(0.8732%). The result is directionally consistent with, rather than divergent
from, the prior 192-game simulator confirmation: 141-50-1, score 0.7370,
+0.8021 stocks/game, and 92 timeouts. The present point estimates are higher,
but **N=4 cannot establish an improvement or a transfer rate**. In particular,
the prior run varied the policy seed with the game seed whereas this diagnostic
holds the policy seed at 0, so the two estimates are not inferentially
exchangeable.

## RNG separation and balance

Each cell ran in a fresh Python process, reloading both models and passing seed
0 to both policy constructors. A private wrapper changed only the argument to
`farm.run.brain`; the distinct CLI seeds 16600-16603 continued into
`MatchConfig` as game RNG seeds. The wrapper also rejected any unexpected
incoming game seed. Thus policy RNG was reset to 0 as in Dolphin while game RNG
could vary independently. Four different frame counts (18,011; 25,314; 17,574;
14,114) and the four distinct recorded seeds confirm that the run did not
duplicate one trajectory.

The cells cover BF/FD x candidate P1/P2 exactly once. They ran sequentially on
the user's Mac mini with one lane, one worker and `FARM_FAYNT_THREADS=2`; no
cloud or laptop compute was used. Wall interval was 01:11:03-01:15:18 CET on
2026-11-29. There was no selective retry.

## Integrity

The run used a private runtime directory and did not edit the shared runtime.
All four raw JSONL files contain exactly one row, the analyzer validates their
cell, stage, port, seed, policy and metric invariants, and no matching process
remained after completion. `runtime_attestation.json` pins the effective source
and raw hashes. Recompute the summary from this directory with:

```sh
python analyze.py raw --out result.json
```

