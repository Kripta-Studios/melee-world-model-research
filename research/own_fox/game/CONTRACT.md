# Own-Fox train-to-game contract

Frozen on 2026-11-29 before seeing a checkpoint or playing a scored game.

The game lane consumes the native `train/meleebot` checkpoint produced by
`meleebot.model.save`. The effective artifact is a PyTorch dictionary with
`config`, `state`, `params`, `ranks`, `step` and training traceability fields.
The required configuration is `pos=rope`, `features=v1`, `context=256`; the
trained rank for this first cycle is `UNKNOWN`. The checkpoint SHA-256 is
pinned by the training manifest before any transport smoke or game.

The runtime is the existing upstream path `MeleeBot -> BotAgent ->
bot_meleebot.Bot -> meleebot.play.Policy`. Raw Slippi pre/post-frame events are
decoded by `RawFrames`, not reconstructed from rounded `GameState` fields.
Each token has 66 numeric values (two 19-value player states plus two 14-value
controllers), two action-state IDs and the character/stage/rank/win/delay
conditions. At delay zero it predicts frame `t+1` after observing frame `t`.

The output ABI is the ordered heads `shoulder(3), cstick(9), stick(40),
buttons(32)`. Main-stick centres are checkpoint buffers on the game's -80..80
grid. C-stick is neutral or one of eight directions. Shoulder classes decode
to 0, 60 or 140 on the raw 0..140 scale. Button classes are a bit mask over
A, B, Z, X|Y and L|R; this runtime emits A, B, Z, X and L, uses analog L for
the shoulder value and leaves R analog at zero. `preflight.py` checks the full
decode domain before Dolphin is allowed to start.

Scored evaluation is exactly the eight cells in `prereg.json`: four against
CPU 9 Fox and four against frozen Faynt 10M-Arena Fox, each Battlefield/Final
Destination x candidate P1/P2. It is local, bounded and descriptive. It does
not establish an official rating or authorize publication.

