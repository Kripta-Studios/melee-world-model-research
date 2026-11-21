# RunPod RTX 4090 calibration summary

The sealed train/val-only calibration completed all six 2,000-step FP32/math
runs and all six five-step smoke runs. No test data or model weights were read
or copied into this evidence.

| Model | Encoder | Train s | Samples/s | Portable speedup | Peak VRAM MiB | Temp °C |
|---|---|---:|---:|---:|---:|---:|
| q | prereg | 37.59 | 54,485 | 8.42× | 563 | 42–47 |
| q | prereg16+items | 46.74 | 43,814 | 6.58× | 848 | 43–53 |
| W0-S-AR | prereg | 248.56 | 8,239 | 13.54× | 4,114 | 38–62 |
| W0-S-AR | prereg16+items | 290.42 | 7,052 | 10.84× | 6,476 | 38–62 |
| W1-L | prereg | 131.79 | 15,540 | 12.19× | 4,959 | 42–63 |
| W1-L | prereg16+items | 198.39 | 10,323 | 9.71× | 7,063 | 42–62 |

The portable comparison includes all three local base runs and all three local
prereg16+items runs. Protocol controls match: FP32/math, TF32 disabled, batch
1,024, 2,000 steps, four threads, train/val only, and no evaluation. The rate
ratios are operational cross-environment comparisons, not isolated GPU-only
effects: local ran on Windows with Torch 2.10.0+cu128, while Runpod ran Linux
with Torch 2.9.1+cu128. On the RTX 4090, prereg16+items increased train time
relative to the paired base encoder by 24.4% for q, 16.8% for W0-S-AR, and
50.5% for W1-L.

Thermal telemetry was sampled every 20 seconds. Remote block-throughput CV was
3.1–7.8%, with a maximum observed temperature of 63 °C and no sign of the high
temperature throttling seen on the portable reference. Conservative speedup
ranges are 5.65–15.67× for q, 13.11–14.27× for W0-S-AR, and 8.60–18.72× for
W1-L. The q and W1-L intervals are wide because they include the recorded
portable thermal range; W0's interval captures remote variation only.

The Pod was created at 22:21:17.690Z for $0.89/hour and reached `profile.PASS`
at 22:48:57Z. Compute through that milestone was 1,659.31 seconds, approximately
$0.4102. The runner attributed $0.3915 to the profiling phase. The Pod is now
API-confirmed `EXITED`. Runpod API v2 did not expose `stoppedAt`, so final GPU
cost is reported as a defensible interval: $0.5259–$0.5546, based on the last
confirmed accessible/idle observation at 22:56:45Z and the first auditor API
observation of `EXITED` at 22:58:41Z. Storage is separate. This total Pod cost
includes smoke, CAL, the post-CAL microprofile, and idle time; the microprofile
is not attributed to the six CAL runs.

The machine-readable companion records exact timing, configuration and log
hashes, dataset identities, limits, smoke timings, and uncertainty metadata.
