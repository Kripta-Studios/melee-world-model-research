# Preserved first simulator attempt

The first full 32-cell execution completed on the Mac CPU before the aggregate
writer rejected it. This happened after training and after outcomes were
visible. It is retained rather than silently replaced.

The root-equality check hashed the complete `FRAME`, including the controller
pads emitted during countdown. Countdown inputs do not affect the initial game
state, but the two policies emit different pads, so all matched root hashes
differed and the script raised `RuntimeError: unmatched simulator root:
42600/0` before writing `result.json`.

Observed outcomes were deterministic by stage and side. With candidate on side
0, both policies had stock differential +2 on Battlefield and +4 on Final
Destination. With candidate on side 1, next-control had -2 on Battlefield and
-4 on Final Destination; chunk had -1 and 0 respectively. Every cell recorded
zero damage and zero contact. Thus the already-seen mean stock differential was
0 for next-control and +1.25 for chunk, entirely from falls in a no-contact
matchup. These are not hidden and are not evidence of combat strength.

The post-run technical correction hashes both player-state records plus stage,
characters and frame id, while excluding only countdown pads; it checks the
matched root immediately after the second arm, before accepting/comparing that
pair. The complete campaign is rerun and written separately.

A second attempt stopped after the first matched pair: player-state digests
still differed, showing that the simulator did not in fact make arbitrary
countdown inputs state-neutral. Both observed stock outcomes were again +2 and
zero damage. The final technical correction sends raw neutral inputs before
frame 0 for every arm, then performs the same immediate root gate. No training,
seed, active-frame policy or outcome rule changed.

