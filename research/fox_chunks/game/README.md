# Dolphin A/B: causal chunks versus next-control BC

This directory owns the real-game diagnostic only. Training, adapters,
checkpoints and offline/simulator evidence live in sibling directories.

`prereg.json` freezes a resource-bounded ladder: smoke, four main cells blocked
by policy seed/stage/port, and a four-cell new-seed replica only after signal.
The game RNG itself is not fixed, so the A/B is not a common-random-number
counterfactual. CPU9 must pass stably before
Base is opened; Base must pass before Arena. `analyze.py` fails closed on
missing, duplicated, unpaired or technically excluded rows.

E1 first-hit is intentionally absent until its independent new-root offline
gate supplies a checkpoint and exact ABI. It is not forced into Dolphin merely
to fill the schedule.

## Result

The transport smoke completed for both arms with exact checkpoint/arm readback,
nonempty controller output and zero nonfinite or out-of-range values. Both lost
0-4 to CPU9.

The four-cell main block then finished 0-4 and 0-16 stocks for each arm. Every
blocked stock-margin contrast was zero, so the frozen replica-signal gate
failed. No new-seed replica, Faynt Base or Faynt Arena game was opened. See
`replays/summary.json` and the sanitized ten-replay bundle.

From a clone with `peppi-py` installed, verify the public artifact without an
ISO, weights or raw run directory:

```bash
python research/fox_chunks/game/verify_public.py \
  --manifest research/fox_chunks/game/replays/manifest.json
```
