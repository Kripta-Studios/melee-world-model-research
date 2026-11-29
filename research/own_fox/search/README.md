# Own-Fox E2 tactical search pilot

This lane tests one narrow idea: retain the from-scratch BC Fox as the action
prior, but at each playable simulator frame form a deterministic width-4 beam
over its autoregressive controller heads and branch each candidate for eight
frames with `EnvBatch.checkpoint/rollback`. The chosen action maximizes a
transparent stock/damage/stage-safety proxy, regularized by the BC log
probability. The first action is committed for three simulated frames, then the
greedy own action is repeated; the opponent's current greedy action is repeated
through the branch.

The top-1 arm is the same checkpoint, hidden state, conditions, opponent and
headwise-greedy decoder with no branching. `prereg.json` freezes four paired
simulator seeds, alternating Battlefield and Final Destination. They are
disjoint from the eight frozen Dolphin seeds in `../game/prereg.json`. No
replay, test set, RunPod or Dolphin is used here.

The implementation reuses the upstream `meleebot.rl.Actor`, so the model gets
the same causal features and ring cache used in simulator RL. Hypothetical E2
steps alter only native simulator state; rollback restores the causal root and
does not touch policy caches. `test_planner.py` verifies deterministic beam
output, causal candidate selection and root restoration with a dependency-light
fake simulator.

## Run on the Mac CPU

With `MSL_DATA_DIR` and the native melee-sim core configured:

```sh
python -m pytest research/own_fox/search/test_planner.py -q
python research/own_fox/search/pilot.py \
  --checkpoint research/own_fox/train/weights/step1000.pt \
  --source-root sources/mateo19182__melee-llm/train \
  --threads 2 --out research/own_fox/search/result.json
```

This is deliberately not wired into the live Dolphin bot: Dolphin cannot fork
an arbitrary current state into `melee-sim` exactly. Even if the paired proxy
improves, four short Fox/Fox simulator pairs do not establish game strength.
The rollout assumes a repeated opponent action, and the score is neither a
learned nor calibrated value. The earlier E2 cost probe measured roughly 0.38
ms p50 for K=4,H=8 simulator branching on the same Mac, but the end-to-end
pilot separately records both branch latency and total search overhead,
including beam construction and action marshalling.

## Pilot result

The preregistered Mac run used the sanitized step-1000 release
(`899dae3d…`) from 11:48:25 to 11:48:50 CET. Search changed **0/7,200**
decisions, so all four paired proxy deltas were exactly zero. It therefore did
not improve over greedy decoding in this pilot. Branching K=4,H=8 cost
0.47–0.49 ms median by cell and total search overhead cost 0.77–0.79 ms median;
each search arm simulated 57,600 hypothetical frames.

This is a negative, mechanism-level result. Two Final Destination pairs lost
two own stocks in both arms, while Battlefield pairs remained at four stocks;
no damage was registered at the endpoint. Because the regularized proxy never
overrode top-1, the experiment measures selector inactivity and cost, not the
quality of alternative actions. `result.json` is the public, valid-JSON copy:
the external raw result is retained by SHA-256, its absolute checkpoint path is
replaced by a repository-relative identifier, and undefined baseline latency
fields are represented as `null`.

A separately frozen post-hoc diagnosis then followed greedy top-1 for 600
frames on new seed `5026112901`. The four decoded raw actions were not all
identical in any decision, yet their eight-frame tactical proxy tied in all
600 decisions (maximum score range `0.0`). Thus the inactivity was caused by
an insensitive short-horizon proxy on these roots, not by duplicate candidates
or the BC prior suppressing a tactical preference. The frozen rule prohibited
an adjusted evaluation when no tactical alternative appeared, so no further
search run was made.

## Integrity verification

`executed_code/` contains the byte-exact planner and pilot recovered from the
Mac staging directory. Their hashes match `result.json`; the published source
differs only in three output-hardening changes made after the run: undefined
latencies become `null`, the checkpoint path is logical instead of absolute,
and JSON rejects non-finite numbers. No scoring, branching, decoding or outcome
logic changed.

Run `python research/own_fox/search/verify.py` from any working directory. It
checks the recovered and published source hashes, checkpoint, preregistrations,
public evidence, disjoint game/diagnostic/evaluation seeds, all four paired
outcomes, the 7,200-decision zero-change count and the 600 diagnostic proxy
ties. It was exercised both from the repository and from the system temporary
directory with the checkpoint check enabled; both returned `PASS`.
