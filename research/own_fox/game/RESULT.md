# Own-Fox closed-loop result

## Outcome

The first policy trained from random initialization loaded and controlled Fox
correctly, but did not yet learn viable closed-loop play.

| Checkpoint | Opponent | Games | Record | Stocks | Mean margin |
|---|---|---:|---:|---:|---:|
| step1000 `899dae…8b94` | CPU 9 Fox | 4 | 0–4 | 0–16 | −4.0 |
| step1000 `899dae…8b94` | Faynt 10M-Arena Fox | 4 | 0–4 | 0–16 | −4.0 |
| step5300 `c8ba48…3cff` | CPU 9 Fox, paired cells | 4 | 0–4 | 0–16 | −4.0 |
| step25300 `d9d54a…9a88` | CPU 9 Fox, paired cells | 4 | 0–4 | 0–16 | −4.0 |

All sixteen scored replays ended naturally with `EndMethod.GAME`. There were no
LRAS endings, external timeouts, bot errors, retries or overwritten cells. The
replay placement, final PostFrame stocks/percents and runner winner agree for
every game. All three checkpoints lost all four stocks without taking one. The
step5300 escalation gate failed because neither score nor stock margin improved.
Step25300 also won none of its CPU9 games, so its preregistered conditional
Faynt block was not run.

## Runtime evidence

The step1000 sanitized checkpoint is bit-exact in state/logits to its raw
training artifact. Preflight checked all 34,560 discrete physical decodes and
measured CPU/2-thread p50 2.08 ms and p95 4.40 ms. Its 250-frame Dolphin smoke
had zero errors, model p50/p95 2.40/12.82 ms and round-trip p50/p95 2.96/14.36
ms. The scored block processed 22,145 game frames in 558.13 s (39.68 frames/s
aggregated); per-game model p50 ranged 2.72–9.63 ms and p95 8.00–50.05 ms.

Step5300 also passed 34,560 decode checks (preflight p50/p95 0.94/1.29 ms) and
a zero-error 250-frame smoke (model p50/p95 1.66/3.77 ms; round-trip
2.01/4.63 ms). Its four games processed 16,580 frames in 226.33 s (73.25
frames/s); per-game model p50 ranged 2.04–3.42 ms and p95 4.10–41.49 ms.

Step25300 passed the same decode and lineage checks. Its isolated preflight was
temporarily slow (p50/p95 18.34/25.61 ms), while the same-checkpoint 250-frame
Dolphin smoke measured model p50/p95 1.77/3.48 ms and round-trip 2.25/4.20 ms
with zero errors. Its four games processed 16,355 frames in 559.58 s (29.23
frames/s); per-game model p50 ranged 2.85–36.63 ms and p95 14.95–71.22 ms.
`fast` mode blocks on every decision, so latency slows wall-clock throughput
instead of dropping controls.

## Traceability and interpretation

- Initial preregistration SHA-256: `74df2a43358cfc578f7b142f6eebc8fd8d32225d27a74eedb4a741a28525d99b`.
- Exact step1000 training-manifest gate: `e2f83ad0645e147a3dacf403f5e995646958f84efbcd82e26fc3823cfc51c452`.
- Exact step5300 sidecar gate: `0995c777759411c060ee4887d694024103409d730e565831fce21461d130ec91`.
- Final step25300 preregistration: `11c2d05359b925dab4af74507fe5b415a1658c987f11b4b6a945a97180fbf626`;
  sidecar `6bdf5c695352aa50a4b13a672d3c3bac2acb6f57c42ac363f942d15ecc643515`.
- Scored manifests: `manifest_step1000.json` and
  `manifest_step5300_cpu9.json`; final comparison `manifest_step25300_cpu9.json`.
- Deterministic twelve-replay bundle:
  `replays/own_fox_scored_replays.zip`, 2,811,661 bytes, SHA-256
  `31b554e469204092ac844cb23ce49eb1803d6c184dc44c4ef4d0cc7f3d6ca081`.
- Separate final four-replay bundle (historical bundle unchanged):
  `replays_step25300/own_fox_step25300_cpu9_replays.zip`, 1,145,964 bytes,
  SHA-256 `cc7aa6995ef7ac839f8696347b53e11636d0652ada07e847f2fafc5b96827e70`.

The bundle contains only bot/CPU replays with empty player identity fields; it
contains no ISO, weights, environments or raw logs. The policy is causal at
D=0: it reads raw Slippi state and prior controllers and emits the next
controller; it has no future-state or Dolphin rollback access.

The lower offline loss did not translate into a stock taken in these games.
Distribution shift and accumulated control errors are possible explanations.
The CPU 9 comparison reused the same cells for all three checkpoints. Four
games per block give a limited strength estimate. None met its promotion
criterion.

