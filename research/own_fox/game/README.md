# Own-Fox game lane

This directory holds the protocols, Dolphin runner, scored manifests and
Slippi replays for the Fox policies trained from random initialization.

The order is strict:

1. run `preflight.py` in the upstream `train/.venv` and pin the checkpoint;
2. link that exact checkpoint as `data/train/runs/<run>/last.pt` in the live
   `melee-llm` checkout;
3. run `smoke_transport.py` under `taskset -c 28-31 nice -n 15` with
   `DISPLAY=:0`, `MELEE_HEADLESS_DISPLAY=:0` and
   `APPIMAGE_EXTRACT_AND_RUN=1`;
4. only if both JSON gates pass, run `run_block.py`; it stops on the first
   technical failure and never overwrites or rerolls a cell;
5. run `validate_block.py` with the main `melee-llm/.venv` to parse all eight
   Slippi replays and emit the final manifest.

Raw logs remain on the evaluation host. Each four-game block measures the
specified opponents, stages and ports. The official rating is maintained
separately by the benchmark organizer.

The preregistration was frozen at `2026-11-29T11:16:10+01:00`, before any
checkpoint was delivered or game was run. Its SHA-256 is recorded in
`PREREG.sha256`.

Completed results are summarized in `RESULT.md`; the two semantic manifests
and the deterministic public replay bundle are kept alongside this harness.
From a clone with `peppi-py`, verify the bundle with:

```sh
python research/own_fox/game/replays/verify.py
```

