# W1-L seed-1 paired action ablation

## Outcome

The paired training completed locally on an RTX 5070 Ti after two RunPod bootstrap attempts failed
before training. Both final arms used the same 512-train/128-val subset, seed 1, 4,883 steps, batch
1,024, optimizer, schedule, W1-L architecture, 2,326,468 trainable parameters and validation
checkpoint-selection loss. The only experimental intervention is `w1l_no_actions`.

The action arm's selected validation loss is **6.1594404578**; the zero-action control's is
**6.1994580925**. This is a 0.040018 absolute (0.65% relative-to-control) advantage for action
conditioning on the preregistered latent/decoder training objective. It is not evidence of improved
gameplay.

The fixed 1,024-player-prediction observable panel at a four-frame horizon is mixed: action
conditioning has slightly better position error (MAE 14.8947 vs 15.0348; RMSE 28.1099 vs 28.4139)
and action accuracy (20.3125% vs 20.1172%), while its action NLL is slightly worse (3.3030 vs
3.2758). See `fixed_panel.json`; it is explicitly diagnostic and not a gameplay evaluation.

## Intervention

The action-conditioned arm retains both players' raw controls, their visibility bits and the learned
role token after `act_self`/`act_riv`. The control multiplies exactly that post-embedding predictor
context by zero in both the one-step and recursive-rollout paths. It retains the same action modules,
parameters, encoded state history, stage, targets, RNG consumption and optimizer structure.

Final checkpoint configs differ only in run provenance/name and `w1l_no_actions`. The broad
`env.code_sha256_16` provenance differs because unrelated packaging files under `pilot/e1` changed
between starts; checkpoint state keys/shapes are identical (149 tensors), and the portable source
snapshot plus normalized configs are in the release asset.

The earlier smoke count (2,317,186) used a 162-action smoke vocabulary. Final training uses the
179-action train/val vocabulary and therefore 2,326,468 parameters. The exact delta is 17*32 in the
feature action embedding plus 2*17*(256+1) in the decoder. Both final arms use the same vocabulary.

## Data and evidence

The deterministic subset contains 6,183,458 rows. Game-selection SHA-256 is
`5beff46ec9702de647cdc61bead1e0ef7c15e08ee6e94cf1399e5d887ccb5be0`; cache-index SHA-256 is
`6c39d723b4d02fe9559adb652c75b77d7cace582180f42d9cc0cbe01a0bfb4ed`. It includes no test,
holdout, projectiles, replay files, credentials or private source paths.

Final checkpoint SHA-256 values:

- Actions: `20a9335437bd1e3f3e8de802cda888fbb0d4a6d74950dbf00dee16b82d116491`
- Zero actions: `30425864016be93702a4dab4452ccab28e359383c67454a8cfd31a00885c76e8`

The release-ready ZIP is
`D:\melee-data\neutral2-release-assets\w1-action-ablation-20261129.zip`, 15,914,032 bytes,
SHA-256 `f512099ea7bb351fd05cf4acbcbf511a092c696c41697679332bb14bdcfe9c01`.
It contains two full safetensors state dicts, sanitized configs, hashes, fixed-panel results and the
portable source archive. ZIP extraction, every inner hash and both 149-tensor safetensors files were
verified. Kripta-Studios published the archive and verified its GitHub SHA-256. [Download both weights](https://github.com/Kripta-Studios/melee-world-model-research/releases/tag/e1-owned-checkpoints-20261129)

## RunPod audit

No cloud training occurred. Attempt 1 ran 2026-11-29T01:19:15Z–01:20:25Z and failed because the
image lacked Python `zstandard`; attempt 2 ran 01:24:02Z–01:24:46Z and exposed that the image's
system Python lacked NumPy. Both were terminated immediately, with failure logs recovered before
their Network Volumes were deleted. Live billing attributes $0.0199317969 and $0.0129982028 to the
two pods ($0.0329299998 total); both volumes report $0. RunPod final reads return zero pods and zero
Network Volumes.

Local action training took 2,416.9271 seconds; zero-action training took 2,165.8555 seconds. The
exhaustive post-checkpoint evaluator was stopped symmetrically after each checkpoint to release the
GPU; the fixed reduced panel replaces it for secondary observable diagnostics.

## Public curve trace

`training_curves.json`, `.csv` and `.svg` export the complete persisted training/validation history
without local paths. `panel_ids.json` publishes reproducible pseudonyms for every observable-panel
anchor and perspective without exposing replay hashes or frame offsets. See `TRACEABILITY.md` for
independent checks and exact recalculation instructions. These repository additions do not alter the
already-published release asset.
