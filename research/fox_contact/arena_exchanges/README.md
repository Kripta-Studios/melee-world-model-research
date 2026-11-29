# Faynt Arena exchange diagnosis

## Scope

This is a diagnostic analysis, not imitation learning. It verifies and reads
all 33 authorized `neutral2` versus Faynt-Arena bot replays: the four original
stage/port games and the 29 eligible games from the assigned N32 campaign. The
campaign's published semantic trajectory hashes collapse those games to 19
exact unique trajectories. Repeated trajectories are not treated as new
independent evidence.

The output contains observed attack IDs, distances, outcome windows and
aggregate reaction action-state IDs. It deliberately excludes physical
controller buttons, sticks and candidate action labels. `verify.py` rejects
those fields if they appear.

## What beats Faynt in these replays

Among the 15 winning unique trajectories:

- 261 neutral openings were observed: **248 melee, 13 laser**.
- 59 Faynt stocks were taken. Their attributed opening was **55 melee, 4
  laser**.
- Opening distance was 12.37 units median, IQR 7.72–16.41.
- Opening-to-stock time was 187 frames median, IQR 159–242.5.
- Conversion-opening hitboxes were bair 19, shine 15, up-smash 15, laser 4,
  dash attack 2, up-air 2 and unresolved attack ID 55 twice.
- Final recorded hitboxes were up-smash 21, bair 20, shine 10, laser 4, up-air
  3 and dash attack 1.

The close-melee pattern holds across both stages and ports. The exact per-cell
counts are in `neutral2.by_stage_port_unique` in `result.json`.

## Duelist comparison

The available Duelist-v1 versus Arena BF/P2 replay is a losing 0–4 game. It has
only two detected neutral openings; both are laser openings at a median distance
of 56.67, and it takes zero stocks. This is one descriptive replay, not a
matched estimate, but it exposes a concrete mismatch: Duelist creates remote
chip openings where successful neutral2 trajectories most often create
close-range melee openings and finish with up-smash/bair/shine.

## Aligned adjustment

`policy_v3_counter.py` is a separate macro policy layered over Duelist-v2. It
does not copy a replay sequence. It uses only aggregate findings:

- punish confirmed grounded vulnerability below 15 units with shine;
- reserve up-smash for confirmed grounded high-percent punishes;
- use bair only as an airborne vulnerable-opponent continuation;
- retain v2 recovery and ledge safety.

Three state-level tests pass for shine, up-smash and bair selection. The user
and coordinator authorized CPU9 and Arena evaluation; launches are queued
sequentially to respect current host load. Until those result files exist, this
artifact makes no claim that v3 takes stocks.

## Attribution definitions and limitations

An opening is candidate damage after at least 90 event-free frames or a stock
reset. Consecutive percent increments form one hit event. A zero-hitstun damage
event is classified as a laser projectile; this is an operational inference
because the projectile item can disappear on the hit frame. Melee attack names
use Slippi `last_attack_landed`; unknown ID 55 remains unresolved rather than
being guessed. A stock conversion is linked to the most recent opening and
candidate damage event on that stock. Delayed edgeguards and self-destructs can
make that attribution ambiguous, so the report remains descriptive.
