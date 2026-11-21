# E1 reduced campaign: RTX 4090 training and validation cost projection

Status: diagnostic estimate, not an execution admission and not a scientific result. No test/holdout data were opened. Prices use the observed Pod rate of **USD 0.89/GPU-hour**; storage and taxes are excluded.

## Sources and formulas

- Campaign inventory: `main.json` (30 runs), `heads.json` (60 runs), and `controls.json` (35 runs), all with 4,883 steps and batch 1,024.
- Six profiling runs used FP32/MATH, TF32 off, 2,000 steps, batch 1,024 and `--no-eval`. A 4,883-step estimate uses the contract formula `profile total_seconds / 2000 * 4883`.
- Full validation has 333 games, 3,238,388 frames and **805,808 anchors** at stride 4 (`ceil((n-47)/4)` per game).
- The cost probe fixed the first two validation games by SHA-1 before execution: `00e4223851539c47b8022b05c7780328a7860e83` and `00f4392b0293478c0be79d37f53fbf7a885dfd22`, totaling 4,179 anchors. It used the six profiling checkpoints, both regimes, the real evaluator control flow, default variants/K=8, and `eval_batch=256`. It emitted timing and forward counts only; no predictive metric was written or used for selection.
- Full-validation estimate per case is `probe_seconds * 805808 / 4179`. This is anchor-ratio extrapolation from two deliberately fixed games, **not a confidence interval**. The reported prudent sensitivity applies the contract's 25.1054804% slowdown headroom; it is not a statistical interval either.

## Measured training profile and 30 main runs

| Family | Base 2k s | Alternative 2k s | Ten 4,883-step runs (h) | Cost USD |
|---|---:|---:|---:|---:|
| q | 45.064 | 56.388 | 0.344 | 0.31 |
| W0-S-AR | 255.939 | 301.352 | 1.890 | 1.68 |
| W1-L | 139.674 | 208.669 | 1.181 | 1.05 |
| **Main total** | | | **3.415** | **3.04** |

The 60 frozen heads and 35 controls were not profiled on the RTX 4090. Retaining the sealed contract estimates gives 7.6 h and 4.6 h respectively. Therefore training all 125 runs is **15.615 h / USD 13.90 point estimate**, or **19.535 h / USD 17.39** with the contract headroom. The latter is prudent but remains EST for heads and controls.

## Validation probe and extrapolation

| Evaluator / architecture | Probe seconds (4,179 anchors) | Full-val h per run |
|---|---:|---:|
| q base | 0.755 | 0.040 |
| q alternative | 0.592 | 0.032 |
| W1 base | 10.838 | 0.580 |
| W1 alternative | 18.438 | 0.988 |
| W0 base | 37.725 | 2.021 |
| W0 alternative | 51.716 | 2.770 |

Applied to the actual inventory:

| Validation component | Runs represented | Estimated h |
|---|---:|---:|
| main q | 10 | 0.361 |
| main W0 | 10 | 23.953 |
| main W1 | 10 | 7.840 |
| 60 heads + 35 controls | 95 | 3.449 |
| **All validation** | **125** | **35.603** |

The 95-run head/control row uses the q probe rate as a proxy (**50 base and 45 alternative runs**); the 10 main q runs are accounted for only in the separate `main q` row. Vhat and frozen-encoder evaluator rates were not separately measured. Point validation cost is **USD 31.69**. With the contract headroom it is **44.541 h / USD 39.64**.

The dominant unmeasured-before-probe cost was W0 validation. For one W0 run, defaults perform about 734.9 million W0 rollout sample-steps plus 464.1 million q forwards for `present_q`. Across ten W0 runs this dominates the campaign. W1 adds about 90.3 million rollout units per run. The ten periodic 16-batch validation-loss checks in training do not measure this final evaluation workload.

## Executability findings

The sealed profiling snapshot cannot execute final W0/W1 validation with `--data-device cpu`:

1. W1/W0 pass a CPU perspective index to a CUDA prediction tensor in `DT.persp`.
2. W0 constructs a CPU random generator but requests CUDA samples in `sample_q`.

The cost probe used a device-alignment shim for W1 and a CUDA-resident two-game subset for W0, both explicitly diagnostic. The fixes now present in the worktree require a new snapshot/seal before any remote validation. There is also no sealed standalone focal/eval-only runner; current main commands evaluate inline and use all default variants/horizons.

## Gate and budget recommendation

The authoritative local compute ledger after recalibration is 5.1454 h. Adding the six Pod profiles (~0.280 h) and this cost probe (~0.033 h) gives approximately **5.46 h observed** before main execution. With an 8 h failure/thermal reserve:

- point all-in: `5.458 + 15.615 training + 35.603 validation + 8 reserve` = **64.677 h**, numerically under the 75 h gate;
- prudent sensitivity: `5.458 + 19.535 training + 44.541 validation + 8 reserve` = **77.535 h**, above the 75 h projection stop (but below the 80 h absolute cap).

Accordingly, the 75 h gate is **not yet safely satisfied**. Do not admit the 125-run campaign using only the point estimate. First seal the device fixes and a small, representative evaluator calibration (more games and separate frozen BC/q/Vhat timings), then reproject. No two-game statistical CI is claimed.

The **future** remote work (training plus validation) is USD 45.58 point / USD 57.03 prudent at USD 0.89/h. The 5.1454 h historical local ledger is used for the hour gate but was not billed by RunPod and is not imputed as real spend. Pricing every gate hour at USD 0.89/h would yield USD 57.56 / USD 69.01, but those figures are remote-cost equivalents, not expected invoices. Actual Pod rental for profiling/probe remains approximately USD 0.53–0.55. Comparison to a EUR 35 ceiling is not defensible without an explicit exchange-rate convention and the network-volume/storage tariff; even the future USD totals numerically exceed 35.

## Cost reductions that preserve specified metrics

- Train with `--no-eval`, then evaluate the selected checkpoint once in a separately sealed eval-only phase. This removes coupling/retry waste without changing the checkpoint or metric.
- Evaluate only contract-specified outputs (primary q h7/h13; W0/W1 oracle h4/h8; specified I_human and `present_q` secondaries) rather than inherited unused variant/horizon combinations. This requires a prespecified focal evaluator and reseal, but need not change any specified metric.
- Use a safe calibrated evaluation batch (the probe used 256) and deterministic chunking. The current default 4,096 combined with `present_q, K=8` expands to 32,768 trajectories and risks OOM.
- Execute primary and secondary evaluation in resumable, checkpoint-addressed shards. Ordering/sharding may reduce failure waste but must not condition whether a prespecified metric is eventually computed.

## Pod billing closure

Pod `melee-e1-4090` was created at 2026-11-21T22:21:17.690Z at USD 0.89/h and is API-confirmed `EXITED`. API v2 did not expose `stoppedAt` or a final invoice. The last observed active/accessible time and first verified EXITED response bound GPU rental to roughly **USD 0.53–0.55**. The Pod-specific watchdog was removed after EXITED; the persistent volume was preserved. Storage cost is separate and presently unknown.
