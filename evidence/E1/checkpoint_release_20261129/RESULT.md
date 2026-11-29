# E1 owned-checkpoint release asset

Kripta-Studios published and verified both archives. The release tag points to the first 14 models at `73215d8`. The second archive contains the two W1-L action-ablation checkpoints documented at `90f9320`. [Download the 16 checkpoints](https://github.com/Kripta-Studios/melee-world-model-research/releases/tag/e1-owned-checkpoints-20261129)

The release asset is stored outside Git at:

`D:\melee-data\neutral2-release-assets\e1-owned-checkpoints-20261129-v2.zip`

- Size: 63,413,155 bytes (60.48 MiB).
- SHA-256: `4dd90b2d06ab43c346111049b9acad93a4b2b22051030913b201b0476045eeff`.
- Sidecar: `e1-owned-checkpoints-20261129-v2.zip.sha256`.
- The GitHub asset digest matches the local SHA-256 above.

## Scope

The ZIP contains 14 owned checkpoints as plain safetensors state dictionaries:

- three valid local 500-step BC arms: scratch, frozen W0-S and frozen W1-L;
- three valid Mac 500-step BC arms: scratch, W1-L full finetune and frozen W1-L;
- six valid Mac 2,000-step multiseed arms: scratch/full-finetune for seeds 1--3;
- the two owned source encoders W0-S and W1-L.

It excludes the invalid local control, stopped and smoke runs, datasets, replays,
ISOs, credentials, private paths/hostnames, independent holdout material and all
external Faynt weights. It contains no `.pt` pickle checkpoints.

Each model directory has `model.safetensors`, a path-sanitized `config.json` and,
when present, `eval_info.json` and `timing.json`. `MANIFEST.json` records the source
checkpoint SHA-256, safetensors SHA-256, tensor count, selected step/value and exact
reload-parity result. `README.md` gives a short strict-loading example.

## Verification

- All 14 source state dictionaries were converted and immediately reloaded.
- Exact parity was required for every key, dtype, shape and tensor value using
  `torch.equal`; 1,110 tensors were independently reloaded from the completed ZIP.
- The verifier scanned 42 text files and found zero private-path or secret patterns.
- The archive has 56 unique, traversal-safe entries and no `.pt`, `.pth`, `.slp` or
  `.iso` files.
- A clean second build produced the identical archive SHA-256 shown above.
- `build_release.py` and `verify_release.py` compile successfully.

The bundle does not itself choose or grant a project/model license. The repository
owner must attach the intended license before publication if redistribution rights
beyond ordinary copyright defaults are desired.
