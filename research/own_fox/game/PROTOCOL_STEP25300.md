# Prepared final CPU9 comparison (pending checkpoint)

Prepared on 2026-11-29 after the step1000 and step5300 outcomes were known.
It does not authorize a run until the final sanitized step25300-or-earlier
checkpoint, sidecar and SHA-256 are closed and pass the same decode/latency and
250-frame transport gates.

The primary block is exactly four CPU9 Fox games at D=0, rank `UNKNOWN`,
`win=None`, temperature 1 and two CPU threads. It reuses policy seeds
2026112901–2026112904, Battlefield/Final Destination and candidate P1/P2 from
the step1000/step5300 blocks. It uses fresh Slippi ports 52130–52133 and runs
sequentially on cores 28–31. There is no retry or checkpoint selection after
seeing a cell.

Primary comparison: checkpoint score and stock margin against the already
known step1000/step5300 baseline (both 0/4 games, 0–16 stocks). Only if the new
checkpoint wins at least one of the four CPU9 games may a separate, previously
frozen Faynt block run. That conditional block must state its exact checkpoint
SHA, BF/FD × P1/P2 cells, seeds, ports and no-reroll rule before its first game.
Otherwise Faynt is not run.

