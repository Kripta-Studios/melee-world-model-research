# `neutral2` final confirm192

This was the one preregistered final confirmation of frozen `neutral2`, run at
zero external cost on the private Mac mini CPU. No laptop, RunPod, tuning,
interim selection, selective retry, or additional round was used. Seeds
16200–16295 were each played in both raw orientations (192 games, 96 seed
clusters), in two waves of two simultaneous 48-lane processes.

## Decision

**PASS; promote `neutral2` as the selected top-1 variant in the internal
research ranking (not an official or external ranking).** The prespecified
per-seed-pair score was **0.736979**. Its seed-clustered one-sided 95% Student-t
lower bound was **0.683592**, strictly above 0.5. The independent verifier
recomputed the same values directly from all four raw JSONL files.

Overall the candidate recorded **141 wins, 50 losses, 1 draw**, score 0.736979,
and **+0.802083 stocks/game**. Candidate raw A scored 0.760417 (73–23,
+0.8125 stocks/game); candidate raw B scored 0.713542 (68–27–1,
+0.791667 stocks/game). Thus the conclusion holds descriptively in both seats.

## Prespecified slices

| Slice | W–L–D | Score | Stock/game | Timeouts |
|---|---:|---:|---:|---:|
| All | 141–50–1 | 0.7370 | +0.8021 | 92 |
| Stock-ended | 76–24–0 | 0.7600 | +1.2300 | 0 |
| Timeout | 65–26–1 | 0.7120 | +0.3370 | 92 |
| Raw A | 73–23–0 | 0.7604 | +0.8125 | 49 |
| Raw B | 68–27–1 | 0.7135 | +0.7917 | 43 |

Among timeout games the candidate won 65, the control won 26, and one game
drew. Batch scores were 0.7708, 0.7604, 0.7500, and 0.6667 (range 0.1042;
sample SD 0.04764). The two 96-game seed blocks scored 0.7656 and 0.7083.
Stage/port cells ranged from 0.6458 (FD/P2) to 0.8125 (BF/P2), each with 48
games. The paired raw-A minus raw-B orientation difference averaged +0.046875.

Across 4,549,215 candidate frames, `neutral2` selected greedy on 47,357
(1.0410%). It selected on 65.98% of eligible frames where the two proposals
differed and the only alternative was a below-threshold margin.

## Integrity and timing

All four raw files contain exactly 48 rows. Every batch has exactly 12 games in
each candidate BF/FD × P1/P2 cell. Every seed appears exactly twice, once per raw
orientation. Batch wall times were 728.99, 733.21, 754.31, and 746.92 seconds.
The exclusive runtime's effective backend, selector, runner, checkpoint and
arm64 core hashes are recorded in `runtime_attestation.json`; the shared backend
was not used and remained byte-identical.

The preregistration copied a malformed 60-hex config hash from the earlier
replica attestation. Post-run audit measured the effective valid 64-hex config
hash as `e8b97d0ceaf0d6a6f0a6f0b1532ece2fa4d720166407a5662a963867e2b69e81`.
That value independently matches the preexisting source pin in
`ops/route_lock.json:67`. This is transparently recorded as a documentation
transcription defect; the frozen preregistration was not edited, and all
executable, checkpoint, core, revision, design and outcome checks passed.

There will be no further confirmation round.
