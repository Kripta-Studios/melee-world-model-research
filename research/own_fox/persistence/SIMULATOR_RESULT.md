# Closed-loop simulator diagnostic

The frozen persistence adapter **does lock into a self-fed controller loop** in
this short diagnostic. Across four paired 1,800-frame runs it emitted exactly
one unique complete controller per run, made 0/7,200 transitions, held the same
controller for all 1,800 active frames, traveled distance 0, and ended with zero
displacement. This blocks game use despite the +0.1221 pp offline gain.

The greedy comparator was itself nearly collapsed: two transitions in 7,200
frames (mean frequency 0.0278%), mean 1.5 unique controllers, and a mean longest
hold of 1,612.5 frames. On Battlefield both arms stayed motionless. On Final
Destination, greedy traveled 1,249.86 units and lost two stocks in each of two
paired seeds, while the adapter stayed motionless and retained four stocks.
Damage differential was zero in every arm because the policies never interacted
meaningfully. Those stock outcomes are therefore not evidence that the adapter
is stronger; they reflect inactivity versus greedy self-destruction.

Paired final-position drift was 0.70 units on Battlefield and 76.0 units on
Final Destination. Adapter-minus-greedy path-distance drift was 0 on
Battlefield and -1,249.86 on Final Destination. This is a deterministic
simulator collapse diagnostic only (`n=4`), not validation, Dolphin performance,
or a game-strength estimate.

The run used Mac arm64 CPU, two threads, Python 3.12.16, PyTorch 2.15.0 and the
same search-lane environment/data directory. Seeds were 4026112901..4026112904,
alternating stages 31/32, against the deterministic greedy BC opponent. The
checkpoint was the sanitized search release `train/weights/step1000.pt`, SHA-256
`899dae3dd353f8091a12c60cd3599d2beebaf66bd787e4633a7f9899ada08b94`.
It is not byte-identical to raw `last.pt`, but `train/weights/release_verification.json`
certifies identical config/ranks/step, bit-exact CPU probe logits and identical
raw/release state digest
`115c8e10190d4fdf71ec446efebef4c398138d058861243e2f7333f328c92e50`.

One pre-result attempt stopped before producing evidence because the Mac schema
stores position as a two-vector `pos`, not `pos_x`/`pos_y`. Only that field read
was corrected; threshold, arms, seeds and measurements remained frozen.

Evidence: `simulator_result.json`, SHA-256
`38abea2ca45ef8f89bf35778eb882dc64aa24abfe04fe63989c665a13997540f`.
Runner: `closed_loop_sim.py`, SHA-256
`ba7358b17da434037a662c8139d6a1681449b264bbd479be4ee4c36b83efc913`.
No replay data, Dolphin, portable GPU or RunPod was used.
