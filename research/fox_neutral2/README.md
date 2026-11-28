# Fox `neutral2`: two proposals gated by model confidence

## Policy frozen

This experiment is separate from both `risk1` and recovery. Faynt first samples
its normal temperature-1 controller proposal. From the **same hidden state**,
without advancing the backbone or KV cache a second time, `neutral2` decodes the
greedy autoregressive proposal. Only in grounded central neutral (`percent < 100`,
`|x| < 45`, both players at `y >= -5`) does it substitute greedy, and only when
its joint log-probability advantage is at least **2.0 nats**. There was no tuning
after the first game or after the exploratory N16.

The implementation uses a private Mac runtime directory. The pinned upstream
checkout and its shared backend are not edited by the valid runs. See
[`replica_runtime_attestation.json`](replica_runtime_attestation.json) for the
effective checkpoint, backend, selector, runner, core and repository hashes.

## Exploratory smoke and N16

The valid private-runtime smoke used seeds 15996–15999 and finished 3–1 with one
timeout. The balanced exploratory cohort used fresh seeds 16000–16015 and ended
10–6, +0.6875 stocks/game, with 6 timeouts. Its aggregate is misleading without
orientation:

- candidate as raw A: **2–6**, −0.375 stocks/game;
- candidate as raw B: **8–0**, +1.75 stocks/game.

Therefore N16 was recorded as orientation-confounded and was not promoted or
pooled into the replica. Its four `seed_slot` labels are scheduling slots, not
four independent randomized blocks. The corrected analyzer now records
`seed_slot` and `order_arm` separately; measured scores did not change.

The valid smoke and N16 overlapped in wall-clock time with `cross`'s independent
Mac workload. Their outcomes and raw logs are preserved, but no throughput or
performance comparison is inferred from elapsed time.

## Independent paired-seed replica (N48)

[`replica_prereg.json`](replica_prereg.json) froze the policy, hashes, decision
criterion and design before play. Seeds 16100–16123 were each played twice:
candidate raw A and candidate raw B. Each orientation contains six games in every
Battlefield/Final Destination × candidate P1/P2 cell. The two CPU workers ran in
parallel after `cross` released the Mac; no laptop GPU or paid cloud was used.

Result: **35 wins, 12 losses, 1 draw**, score **0.7396**, stock margin
**+0.9583/game**.

| Slice | W–L–D | Score | Stock margin | Timeouts |
|---|---:|---:|---:|---:|
| candidate raw A | 17–7–0 | 0.7083 | +0.8333 | 10 |
| candidate raw B | 18–5–1 | 0.7708 | +1.0833 | 11 |
| non-timeout / stock-ended | 25–2–0 | 0.9259 | +1.9259 | 0 |
| timeout | 10–10–1 | 0.5000 | −0.2857 | 21 |

In percentage terms, the candidate won **25/27 non-timeout games (92.59%)**.
On timeout it won 10/21 (47.62% raw win rate), with a 50.00% game score after
the draw receives half credit. Timeouts were 21/48 games (43.75%) and supplied
10/35 candidate wins (28.57%); the other 25/35 wins (71.43%) were stock-ended.
This is also the main “camping” limitation: the apparent advantage is strong in
stock-ended games but vanishes under the timeout/tiebreak rule, where stock margin
is −0.2857 rather than +1.9259.

Every stage×port cell has 12 observations; cell scores range from 0.6667 to
0.8333. The preregistered descriptive consistency criterion is met: score is at
least 28/48, both raw orders are at least 0.5, and stock margin is positive.
This is promising replicated evidence, but the preregistration explicitly does
not authorize promotion or a test-set/SOTA claim.

Across the replica, `neutral2` selected greedy on 12,396 of 1,127,669 candidate
frames (1.0993%). It selected 67.72% of eligible frames where the two proposals
differed. Telemetry is separated by orientation in the two arm directories.

## Integrity incident and preserved non-evidence

At 21:45:56 the additive diagnostic backend was mistakenly copied over the
shared Mac backend while `cross` was between processes. It was restored
byte-identically at 21:46:47 (`0c223070…`). `cross` excluded the potentially
affected arm and repeated its full 12×3 run with the verified shared hash. The
first `neutral2` smoke from that window is preserved under
[`invalid_attempt_shared_runtime`](invalid_attempt_shared_runtime) and is not
evidence. All valid `neutral2` runs use the private backend (`5b66a98e…`) whose
resolved `__file__` was checked before launch.

## Artifacts

- `DOLPHIN_ADAPTER.md`, `dolphin_adapter_parity.json`: no-game Mac CPU
  preflight of the real Dolphin bot wrapper, including exact T=1 input/RNG
  parity outside eligibility; external Dolphin classification remains pending.
- `dolphin4/`: preregistered local Dolphin BF/FD × P1/P2 block, replay-derived
  manifest and effective WSL parity proof; result 3–1 and +0.75 stocks/game,
  descriptive only and not an official rating.
- `smoke/`: valid isolated smoke, raw JSONL, telemetry, log and summary.
- `cohort_a/`, `cohort_b/`, `summary.json`: exploratory N16, kept separate.
- `replica48/candidate_a/`, `replica48/candidate_b/`: replica raw evidence.
- `replica48/summary.json`: strict paired-seed/orientation analysis.
- `prereg.json`, `replica_prereg.json`: frozen scopes and designs.
- `replica_runtime_attestation.json`: effective Mac runtime pins.

