# OWN Fox league-RL pilot

## Outcome

This bounded native-simulator pilot is a **negative evaluation result**. PPO changed
the policy and all 28 policy updates passed the preregistered KL guard, but the
accepted final artifact performed worse than its step25300 parent against the same
frozen step5300 opponent on the 32-game paired panel. It is retained as an
auditable experiment, not promoted as a stronger checkpoint.

This experiment does not establish a rating or Dolphin/console playing strength.

## Frozen protocol

The protocol was committed to `prereg.json` before the first evaluation or update.
Its SHA-256 is
`238eb0e73ab817ae67af976adb12cc3b3f73c3053638c65198d8b49e9b7caae5`.

- Parent and KL reference: OWN Fox step25300, file SHA-256
  `d9d54a8701d5a7300ac9aad679e2b8a7e2f2fea23da208abdf40d87509629a88`,
  state SHA-256
  `5bc31d073022f7b48ce56d6dffaaaa19b62820f518f767f4c105292df5dcd942`.
- Immutable training/evaluation opponent: OWN Fox step5300, file SHA-256
  `c8ba48153bf93d5989b1250fefd4c34f835fcd0d7e81142489bd70155a303cff`,
  state SHA-256
  `d4b50c46095306bdb5ab8b9aa2329b6c64a0f1ac16493649f462cdefb24a85af`.
- Runtime: native `melee-sim-light`, two parallel environments, Mac CPU with two
  Torch threads, seed 43001, 2,048 rollout frames per environment and iteration.
- Reward: simulator stock differential plus 0.01 times damage differential.
- Updates: four value-only warm-up iterations followed by at most 28 policy
  attempts. The policy optimizer used learning rate 3e-6, clipping 0.2, and a
  0.1 KL penalty to the immutable step25300 reference.
- Mechanical guard: after each tentative update, compute mean
  `KL(old || new)` over the same teacher-forced rollout states/actions and causal
  game mask. Restore both policy and policy-optimizer state if KL exceeds 0.005
  or the loss is non-finite. Stop after at least eight attempts if rollbacks are
  a strict majority.
- Evaluation: seeds 42100 through 42115, two games per seed with learner port
  reversed, identical stage and simulator RNG within each pair, fixed step5300
  rival, and a common 2,400-frame cap. The after evaluation is run only on the
  accepted final artifact.

The parent and opponent file hashes were checked again after training and were
unchanged. `rl_last.pt` is a separate file; neither parent was overwritten.

## Optimization evidence

Training completed all 32 preregistered iterations in 91.23 seconds and collected
126,647 active simulator frames. All 28 policy attempts were accepted; none was
rolled back and the majority-rollback stop did not fire.

| Metric over 28 policy attempts | Mean | Range | Last |
| --- | ---: | ---: | ---: |
| rollout reward sum | -0.8160 | -6.0500 to 2.0800 | -1.8055 |
| KL(old \| new), same rollout | 0.00000784 | 0.00000175 to 0.00001800 | 0.00000268 |
| KL(new \| step25300 reference) | 0.001474 | 0.000016 to 0.003163 | 0.002416 |
| categorical entropy | 1.0919 | 0.8312 to 1.3978 | 1.0655 |
| gradient norm | 0.9516 | 0.6057 to 1.9047 | 0.8570 |

The final state SHA-256 is
`1f96f692e7e87046a9cefa6de3c1922300a178209241d1a216b5632f0dc5786e`.
The serialized `rl_last.pt` SHA-256 is
`1aea036aa3670e69e6a98ec9a44b07543edebd3d94b292f9cc1026f306ab3611`.
The distinct state hash, nonzero gradient norms, and measured reference KL show
that accepted updates changed weights; they do not show that the change helped.

## Paired evaluation

| Metric vs frozen step5300 | Before: step25300 | After: league RL | Change |
| --- | ---: | ---: | ---: |
| score, 32 games (win=1, tie=0.5) | 5.0 | 3.5 | -1.5 |
| wins / ties / losses | 3 / 4 / 25 | 3 / 1 / 28 | 0 / -3 / +3 losses |
| mean stock margin | -1.5938 | -2.0313 | -0.4375 |
| mean damage margin | 2.0740 | 0.2705 | -1.8035 |
| candidate non-neutral input rate | 0.9547 | 0.9584 | +0.0036 |
| candidate input-change rate | 0.3204 | 0.3253 | +0.0050 |
| unique trajectories | 32 / 32 | 32 / 32 | unchanged |

Mean damage dealt/taken was 9.566/7.492 before and 7.822/7.551 after. The input
activity and unique hashes rule out a trivial inactive policy or duplicated
rollouts, but they are not quality metrics. On the preregistered decision panel,
both score and stocks moved in the wrong direction, so this checkpoint is not a
promotion candidate.

## Interpretation and limits

This is evidence that the multi-update PPO path is executable with an OWN Fox
checkpoint, a frozen OWN opponent, measurable native-simulator reward, actual
weight changes, a rollback-capable KL guard, and paired before/after evaluation.
It is also evidence that this particular short continuation did not improve the
chosen evaluation metric.

The panel is small and simulator-only. The same opponent identity was used for
training and evaluation, although evaluation seeds were separate, so even a
positive result would have been vulnerable to opponent-specific adaptation. No
snapshot diversity, held-out opponent, Dolphin game, uncertainty test, or sealed
test set was used. The result therefore supports implementation readiness only;
it does not support competitive strength or a general RL advantage.

## Artifacts

- `prereg.json`: frozen protocol.
- `train.py`: bounded training/guard implementation.
- `train.jsonl`: one record per warm-up or policy iteration.
- `result.json`: acceptance counts and hashes.
- `eval_before.json` and `eval_after.json`: complete per-game paired evidence.
- `rl_last.pt`: non-promoted experimental checkpoint.

