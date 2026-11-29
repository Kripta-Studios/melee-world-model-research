# Own-Fox step-5300 steering block

This preregistered CPU block compares the same step-5300 Fox checkpoint under
`MASTER, win=1` and the control `UNKNOWN, win=None`. Both face step-5300
`UNKNOWN, win=None` at temperature 1 in melee-sim-light. Sixteen new simulator
seeds, two stages and both candidate sides give 32 paired cells and 64 runs.
Explicit candidate and opponent generators reuse the same role-specific random
stream across arms; the opponent remains reactive because its observations are
not held fixed.

The steering hypothesis was not supported. MASTER/win=1 changed every
trajectory, but its stock margin was better/equal/worse in **11/4/17** cells.
Mean paired stock-margin change was **-0.28125** and median was **-1**. Mean
paired cumulative-damage-margin change was **-2.4933**. Candidate score fell
from 0.5625 to 0.5156. The sign varied by stage and side: mean stock delta was
-0.6875 on Battlefield and +0.125 on Final Destination, and +0.5 as side 0
versus -1.0625 as side 1.

Steering did increase activity: mean unique physical actions 250.8 to 257.8,
controller transition rate 0.406 to 0.428, non-neutral input rate 0.729 to
0.757, attack-input rate 0.153 to 0.160, and path distance 3863.9 to 4062.6.
That extra activity did not translate into better paired outcomes here.

Run `python research/own_fox/steering/verify.py` to validate source, checkpoint,
preregistration and result hashes; exact CRN equality; all paired deltas and
summary counts; seed independence; metric ranges; and public-path hygiene.

This is one simulator-only checkpoint/horizon/temperature comparison with 32
paired cells. It neither measures Dolphin strength nor reproduces upstream
E35's data scale, training recipe or opponents. Stage/side breakdowns are
descriptive and were not separately powered.
