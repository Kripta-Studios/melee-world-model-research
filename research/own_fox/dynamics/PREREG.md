# E1 auxiliary-dynamics policy ablation: preregistration

Frozen on 2026-11-29 before any ablation outcome was computed.

## Question and arms

Does an action-conditioned one-step dynamics loss improve a small Fox behaviour-
cloning policy trained from scratch?  The paired arms are:

- `bc`: shared MLP trunk plus the behaviour-cloning controller head;
- `bc_aux`: the identical trunk and controller head, plus a dynamics head and
  `total_loss = bc_loss + 0.25 * dynamics_loss`.

For every seed, the two arms must start with byte-identical shared-trunk and BC-
head tensors, consume the same minibatch indices in the same order, and take the
same number of optimizer steps.  The auxiliary-only head is initialized after
the shared tensors and is absent from the control optimizer.

## Causal and data boundary

- Source: `D:/melee-data/cache/e1_v1_trval/index.json`; execution must refuse
  anything other than `splits={train,val}` and `contains_test=false`.
- Cohort: the first 8 canonical train games and first 2 canonical validation
  games, both player perspectives, every fourth eligible frame.  Samples never
  cross game boundaries.
- At frame `t`, inputs contain state and physical controller values at `t` only.
  BC labels are the physical controller at `t+1`.  Auxiliary labels are the
  standardized change in selected own-player dynamics from `t` to `t+1`.
- The dynamics head is explicitly conditioned on the physical controller at
  `t`.  No state, controller, label, or derived quantity from `t+1` is an input;
  future values are used only inside losses and validation metrics.
- Test, retired-test, holdout, external, and Dolphin/gameplay data are forbidden.
  Validation is diagnostic model selection evidence, not a gameplay claim.

## Frozen pilot

- Seeds: `0, 1, 2`.
- Model: two-layer 96-wide GELU MLP trunk; BC head predicts four stick axes, two
  triggers, and 12 physical button bits.  The auxiliary head is a two-layer
  96-wide GELU MLP over `[trunk_embedding, controller_t]`.
- Optimizer: CPU AdamW, learning rate `3e-4`, weight decay `1e-4`, batch 256,
  160 steps, no schedule.  Torch deterministic algorithms are enabled and no
  CUDA device is used.
- Fixed validation: at most the first 4,096 canonical validation samples.
- Primary metric: final validation BC loss, defined as analog MSE plus button
  BCE.  Secondary metrics: its analog/button parts, button bit accuracy, analog
  MAE, and auxiliary standardized dynamics MSE.  Report every seed and paired
  differences; do not select a favorable intermediate checkpoint.

## Decision rule

Recommend a larger train/validation-only run only if `bc_aux` reduces mean final
validation BC loss by at least 1% relative to `bc`, improves in at least two of
three paired seeds, and neither the mean analog-loss component nor mean button-
loss component is worse.  Otherwise do not expand on this evidence.  Passing
this rule would justify only a larger offline ablation, never a gameplay or
policy-quality claim.
