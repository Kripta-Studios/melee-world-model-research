# E1 first-hit sequence selection result

## Decision

**NO-GO for Dolphin.** The preregistered new-root evaluation found only 6
eligible roots out of 480 (1.25%). Across 1,920 exact candidate branches there
were 1,914 `no_event`, 6 `received_first`, 0 `own_first`, and 0 ties. Model,
BC prior, fixed heuristic, and even the exact-outcome oracle therefore selected
zero winning first-hit alternatives. Both paired deltas and their 95% bootstrap
intervals were exactly 0. No Dolphin run was authorized.

The six eligible roots were confined to seeds `6226112901` and `6226112903`
(three each); the other two evaluation seeds had zero eligible roots. Every
arm used the same eligible roots and ordered candidates. Fit and evaluation
seeds were disjoint. The native checkpoint/root restoration check reported
zero failures.

## What the confirmatory run measures

At each naturally sampled neutral root, four unique actions from the frozen
step-25,300 own-Fox BC prior were committed for three frames. Both players then
held their root actions through a 90-frame exact simulator branch. This is a
causal contrast for that fixed intervention only; it is not a reactive policy
rollout. The frozen checkpoint SHA-256 was
`d9d54a8701d5a7300ac9aad679e2b8a7e2f2fea23da208abdf40d87509629a88`.

The reported `fit.loss=0.693147...` in `result.json` is the **initial closure
loss returned by `torch.optim.LBFGS.step`**, not a final/convergence metric. It
must not be cited as final loss. This serialization defect does not affect the
fitted coefficients, predictions, selection outcomes, confidence intervals or
gate.

`result.json` SHA-256 is
`574672679a0c29e7811274676abdfc7d1ed761497f96f981f1032136413eb836`.
The result records executed code, preregistration, amendment, errata, planner
and checkpoint hashes. Its numeric epoch interval is authoritative for the
execution; copied `started_at.txt`/`finished_at.txt` mtimes are not independent
prelaunch seals. The impossible manually entered preregistration timestamps
remain disclosed in `TIMESTAMP_ERRATA.md`.

## Exploratory reactive-contact diagnostic

Because the primary failure was dominated by censoring, a separately frozen,
post-result diagnostic constructed 256 exact Fox/Fox contact roots and eight
three-frame alternatives per root. Both players then used a deterministic
reactive script. It produced 2,048 rows: 432 `own_first`, 448
`received_first`, 16 ties, and 1,152 no-events, with zero identity failures.
Fit and evaluation each contain 128 roots on disjoint descriptive seeds. Each
seed contributes the same scenario grid and outcome counts (72 no-event, 28
received-first, 27 own-first, 1 tie), showing that constructed geometry—not RNG
variation—dominates this diagnostic.

This dataset proves informative exact branching is technically possible and is
available at `reactive_dataset.json` (SHA-256
`55729664cd96354ff809222c7f02332a4afe47cac99673d4ccb161bcaeb211c5`).
It does not reopen the confirmatory gate: roots are constructed, policies are
hand scripts, and there is no valid 16-frame observational E1 history at these
synthetic roots.

## Historical E1 and limitations

The published E1 W1-L encoder has a real learned dynamics representation, but
its 16-frame cache ABI is incompatible with the own-Fox Actor root state and it
has no first-hit/event head. The executed logistic comparator is explicitly a
no-dynamics model and cannot support an E1 attribution. See
`E1_REUSE_AUDIT.md`.

The completed compatible-history lane in `latent/` used the actual released
W1-L encoder on 1,200 factual replay roots (556 fit / 266 evaluation decisive,
with games disjoint). Evaluation AUC was 0.5000 for the constant prior, 0.5656
for root+action without dynamics, and 0.5300 for W1-L future latent: the dynamics
representation was **0.0356 AUC worse** than the capacity-matched no-dynamics
input. Zero-action and deterministic-random controls obtained 0.5269 and 0.5357;
mean prediction sensitivity was 0.0184 and 0.0367. This is real E1 reuse and a
negative representation result. It remains retrospective/non-contrafactual
because each replay root has one factual future, so it cannot establish causal
sequence selection or reopen the Dolphin gate.

## Same-root test of released W1-L

On 173 eligible held-out simulator roots, W1-L selected an own-first sequence 64 times. The root-plus-action control succeeded 74 times and the BC prior 60 times. Four evaluation seeds covered a scripted exploration policy. [Dataset](v2/) and [selection, controls and verifier](latent/README.md).
