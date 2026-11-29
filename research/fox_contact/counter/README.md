# OWN Fox counter against Faynt Arena

## Verdict

**NO-GO.** This directory contains a real policy-search run, a deployable
candidate and a long paired evaluation, but it does not contain a win over
Faynt Arena.  The candidate won **0/8** long games.  Its unmodified OWN-Fox
control also won 0/8.  The selector improved mean stock margin from **-3.375**
to **-2.000**, and made contact in 5/8 games versus 1/8 for control, but took
zero rival stocks.  Those improvements do not satisfy promotion.

## Policy and rival are different models

The candidate is the independently trained 1.03M-parameter OWN Fox checkpoint
`research/own_fox/train/weights/step25300.pt` (`d9d54a87…`).  `arena_policy.py`
wraps that checkpoint with seven frozen tactical parameters learned by CEM.
The rival is the frozen 10M-parameter `Faynt-10M-Arena` native safetensors
checkpoint (`d3a841e6…`).  Rival tensors are never loaded into or copied to the
candidate.  `policy.json` pins both identities and labels Faynt as rival-only.

## Executed search and confirmation

`experiment.py` ran two CEM generations with six population members and two
training seeds per member in the exact `melee-brute` simulator.  The return was
stock margin plus 0.01 times damage margin.  It then used four unseen short
seeds.  `full_eval.json` is a separate long evaluation on four additional
unseen seeds, Battlefield/Final Destination, both candidate slots, paired with
the same OWN checkpoint without the selector: 16 games total at 2,400 frames.

Faynt used its real parser, controller codec, sampling and recurrent KV cache on
CPU.  The candidate used the normal `meleebot.rl.policy.Actor` recurrent cache.
No rollout rollback is required by `ArenaCounterPolicy`; it consumes the live
OWN observation and emits the normal physical-controller dictionary, so it can
be installed in the existing arena bot wrapper.

## Reproduce verification

Run `verify.py` with the local OWN checkpoint and Faynt `model.safetensors`.
It rejects unbalanced cells, changed identities, any claimed win, and changed
code hashes.  `verification.json` records the passing negative verdict.  The
three pure selector tests in `test_arena_policy.py` verify recovery priority,
near-range macro selection and far-range approach.

The measured WSL run used the real recurrent cache but suffered thread
oversubscription (81 process threads) and took 1,230 seconds for the long batch.
Future runs set OMP/MKL/OpenBLAS/NumExpr limits before importing PyTorch.  That
performance issue does not change the completed game outcomes.

The public result records the checkpoint filename and SHA-256. The original report included a private machine path. The reporting change affects only this field. Original experiment source SHA-256 was `525b9f5ae476d2da728fdf46c1330862d53e0590b9e72719261c17ce799b0dbf`; original private result SHA-256 was `bfddb292b86ff31061c87d4eef361fcdf9b2e21e671fdd7c0c06f5e560eb4314`.
