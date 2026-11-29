# E2 exact branch-cost probe on Mac mini

This bounded probe measures the real CPU cost of simulating alternative Fox
actions from one identical state with the installed upstream `melee-brute`
revision. It uses only the user's arm64 Mac mini and already-extracted game
data. It launches no Dolphin or benchmark games, changes no production game
benchmark, assigns no state value, and computes no regret.

## Contract result

The installed revision supports two exact portable mechanisms on Darwin:

1. serialized `EnvBatch.save/restore` (1,038,300-byte portable savestate);
2. same-match `EnvBatch.checkpoint/rollback` (3,209,576-byte full memory copy).

Both were exercised successfully. The faster write-protected `msl_brute`
take-back and forced search are explicitly Linux-only upstream. In fact,
`melee_brute.Match` unconditionally tried to create that handle and failed with
code 3 on Darwin. The two pre-measurement technical attempts are preserved;
the frozen amendment switches only to a minimal wrapper over the documented
portable `EnvBatch` API.

## Exactness

The root is Fox versus Fox on Final Destination at frame 337, constructed with
`fox.corner(gap=11.5, hop=9)` and match seed 20261129. For every combination of
eight candidate first actions and horizons 1, 8, 32 and 120, the endpoint was
replayed twice from the same root. All 32 comparisons produced byte-identical
savestates, and all eight candidates produced distinct endpoint hashes at each
horizon. Save-load-save of the root was also byte-identical.

This establishes causal replay identity for the measured simulator paths. It
does not establish that the neutral-opponent rollout is a useful value model.

## Latency

The no-search baseline—one real simulator frame with observation, with reset
outside the timed interval—was **6.542 us p50 / 7.542 us p95** over 200 samples.

The practical same-match checkpoint path below includes one preallocated full
checkpoint, rollback+observe before every candidate, the specified rollout and
endpoint read, then a final rollback+observe. Cells have 30 samples; entries
are p50 / p95 milliseconds.

| Horizon | K=1 | K=4 | K=8 |
|---:|---:|---:|---:|
| 1 | 0.122 / 0.128 | 0.253 / 0.261 | 0.424 / 0.431 |
| 8 | 0.154 / 0.157 | 0.381 / 0.394 | 0.658 / 0.674 |
| 32 | 0.266 / 0.279 | 0.829 / 0.847 | 1.537 / 1.563 |
| 120 | 0.610 / 0.623 | 2.208 / 2.233 | 4.370 / 4.402 |

Primitive p50/p95 costs were 34.917/35.544 us for a preallocated checkpoint
and 39.666/40.881 us for rollback plus public observation. Allocation raises
checkpoint p50 to 37.792 us.

Serialized save/restore is exact but much slower: save p50/p95 was
935.438/949.432 us and restore+observe 984.209/994.134 us. Full serialized
decision p50 was 10.992 ms for K=8,H=32 and 13.795 ms for K=8,H=120, versus
1.537 ms and 4.370 ms with same-match checkpointing (7.15x and 3.16x faster).

## E2 status and limits

**E2 branching feasibility is now characterized, but E2 value/regret remains
unimplemented.** On this host, an eight-candidate, 32-frame simulator-only
branch fits in about 1.54 ms p50; eight candidates at 120 frames fit in about
4.37 ms. Those are 235x and 668x the one-frame no-search simulator baseline,
but below a 16.67 ms 60 Hz frame budget in isolation.

This is a lower bound for a planner. It excludes candidate generation, neural
inference, opponent-policy inference, state scoring, orchestration and any
multi-step policy rollout. After the first candidate input, both players are
neutral for the remaining horizon; no claim is made that this estimates match
value. Only one warmed Fox state and one Mac were measured. Fast page-protected
search remains unavailable on macOS; partial-page checkpointing was not
benchmarked. Therefore no action quality, value, regret or game-strength claim
can be derived from these latency results.

Exact budgets, per-cell mean/min/max, endpoint hashes and primitive samples are
in `result.json` (serialized) and `result_checkpoint.json` (same-match copy).
`protocol.json`, its pre-result amendment, and `checkpoint_protocol.json`
record when and why each implementation path was frozen.

## Reproduction

With `MSL_CORE_LIBRARY` pointing to the pinned arm64 core and from the installed
`melee-brute` checkout:

```sh
python benchmark.py --data-dir /path/to/msl-data/raw --repeats 30 --out result.json
python checkpoint_extension.py --data-dir /path/to/msl-data/raw --repeats 30 \
  --out result_checkpoint.json
```

