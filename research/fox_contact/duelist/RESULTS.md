# Fox Duelist: execution record

This lane is an independent, deterministic Fox policy.  It reads only the
current `libmelee.GameState`, uses no learned weights and never reads the
opponent controller.  Raw Dolphin outputs live outside git under
`~/melee-data/fox_contact_game_20261129/duelist/`.

## Frozen v1

The policy frozen after the first CPU9 win is `policy.py`, SHA-256
`125c7e7e53f3cf626fe67c71c8bf5d8245b14c577cb839b664b85352d19290d9`.
Its plan is: reserve recovery; respect the ledge; reactively shield and
shield-grab; up-throw into up-air; short-hop nair from the safe centre; use
up-smash on grounded punish windows; laser once at range.

Real-Dolphin evidence (development games are listed separately from the
four-cell frozen block):

| class | stage / port | result | candidate / rival | raw directory |
|---|---|---:|---:|---|
| development | BF / P1 | loss 0-1 | 139.26 / 136.10 | `dev02_cpu9_bf` |
| development | BF / P2 | **win 2-0** | 89.41 / 120.99 | `dev03_cpu9_bf` |
| frozen | FD / P2 | **win 1-0** | 87.28 / 119.16 | `confirm01_v1_cpu9_fd_p2` |
| frozen | BF / P1 | loss 0-2 | 25.17 / 152.27 | `confirm02_v1_cpu9_bf_p1` |

The other two frozen cells were run by the coordinator: FD/P1 lost by one
stock and BF/P2 lost by one stock.  Therefore the sealed block is **1-3**:
v1 can beat CPU9, but is not a consistent champion.

Against Faynt-10M-Arena, v1 lost 0-4 (82.94% candidate, only 6% on Arena) in
`freeze02_faynt_arena_bf`.  It made only two replay-measured openings, both
lasers, and took no stocks.  This falsified the original assumption that the
CPU9 plan would transfer directly to Arena.

## Iterations

- v2 (`policy_v2.py`) removed speculative nair and camped the entry boundary.
  It failed the worst CPU9 gate BF/P1, 0-3 while dealing zero percent
  (`dev05_v2_cpu9_bf_p1`), so it was rejected before a second Base run.
- v4 (`policy_v4.py`, SHA-256 `79909b26d6f69f695a0f314b2a1648d5b92aafa4b49fc5aa54a12001dbf93155`)
  retains v1's contact-producing neutral but replaces low-percent grab
  attempts with adjacent shine and 7.5-18 unit up-smash.  It also gives
  `EDGE_CATCHING`/`EDGE_HANGING` an explicit get-up.  It **won the worst-cell
  gate CPU9 BF/P1 1-0**, 9.41% to 113.18% (`dev07_v4_cpu9_bf_p1`).  The policy
  selected shine 37 times (28 jump-cancelled) and up-smash 34 times (18
  completed normally).
- The v4 guard activated six times.  Every event is bound to the replay at
  detection, next frame and clear: all six remained on ledge at `f+1` and
  cleared in 9-10 frames.  See [guard_digest.json](guard_digest.json), whose
  replay SHA-256 is `2fe01a6ac23813ba06008fea5eea384ae99646fcc5af1185ff53b501cfc87795`.
- An exact Faynt-10M-Base v1 reference is running to completion in
  `reference01_v1_faynt_base_bf_p2` with one inference thread and isolated
  CPUs.  The earlier v2 Base attempt was supervisor-stopped incomplete after
  oversubscription and remains preserved as `dev04_v2_faynt_base_bf`.
- After passing its CPU9 gate, v4 was promoted separately to exact
  Faynt-10M-Base in `promote01_v4_faynt_base_bf_p1`; this result is not mixed
  with the v1 reference.

## Reproduction

`run_game.py` writes `freeze.json`, `candidate_metrics.json`, `result.json`
and the `.slp` replay into a unique output directory.  A typical invocation:

```sh
PYTHONPATH="$HOME/melee-data/neutral2_dolphin4/runtime:$REPO" \
  "$HOME/melee-data/neutral2_dolphin4/runtime/.venv/bin/python" \
  -m research.fox_contact.duelist.run_game \
  --iso "$MELEE_ISO" \
  --opponent cpu9 --variant v1 --stage FINAL_DESTINATION \
  --candidate-port 2 --seed 5101 --slippi-port 52631 --out "$OUT"
```

No cloud compute was used and no repository was pushed.

