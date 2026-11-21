# RunPod Linux staging (E1 train/val only)

This directory prepares the paired six-arm calibration without creating a Pod,
uploading data, or opening any test/independent-test artifact. All mutating
commands are dry-run by default and require both a valid campaign seal and
`RUNPOD_AUTHORIZED=YES`.

## Fixed execution profile

- Profile: `runpod-linux-e1-v1`
- Image: `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`
- Linux/amd64 manifest digest:
  `sha256:3e874356857adfa3e8faa3fd913b65bd127f77a0fe2e489513e7775e1c1e16b1`
- PyTorch 2.9.1, CUDA 12.8.1, Ubuntu 24.04, Python 3.12
- GPU: RTX 4090; at least 4 vCPU and 32 GB RAM
- Container disk: 30 GB; pre-created Network Volume: at least 50 GB, mounted at
  `/workspace`

`preflight.sh` verifies the observable OS, architecture, Python, PyTorch, CUDA,
GPU, persistent mount, free space, dependencies, sealed payload, and
`train.py --help`. It emits a fresh, profile-bound receipt. The image digest is
also recorded in that receipt; use the platform digest above when creating the
Pod rather than a mutable tag.

## Local bundle and checks

The data bundle is external to Git. On Windows it is normally
`D:\melee-data\runpod_bundle`; in Ubuntu WSL it is
`/mnt/d/melee-data/runpod_bundle`. It contains only the compressed train/val
archive, its manifest, and checksum file. The 5.94 GB raw tar is provenance and
must never be uploaded.

```bash
export E0_DATA=/mnt/d/melee-data
bash pilot/e1/runpod/prepare_bundle.sh --bundle "$E0_DATA/runpod_bundle"
bash -n pilot/e1/runpod/*.sh
python3 -m unittest pilot.e1.tests.test_runpod_bundle
```

Code travels separately as the deterministic `campaign_snapshot.tar` and
manifest built by `pilot/e1/execution_seal.py`. The snapshot is an explicit
allowlist; it excludes holdout acquisition, test caches, checkpoints, and old
results.

## Preferred preload: Network Volume S3 API

RunPod's S3-compatible API can populate a Network Volume before renting a GPU.
The volume ID is the S3 bucket and `staging/e1/...` appears on the Pod as
`/workspace/staging/e1/...`. Create the volume in an S3-supported datacenter,
create a separate S3 API key, and store it in a standard AWS CLI profile. Never
put credentials in this repository or command history.

```bash
aws configure --profile runpod-volume
export RUNPOD_BUNDLE=/mnt/d/melee-data/runpod_bundle
export RUNPOD_SNAPSHOT_DIR="$PWD/evidence/E1/reduced_predictability/archive_runpod_profiling"

# Safe dry-run: prints the complete explicit allowlist, uploads nothing.
bash pilot/e1/runpod/upload_s3.sh \
  --region EUR-IS-1 \
  --endpoint https://s3api-eur-is-1.runpod.io/ \
  --volume-id NETWORK_VOLUME_ID \
  --profile runpod-volume \
  --seal "$PWD/evidence/E1/reduced_predictability/seal_runpod_profiling.json"

# Only after the final seal and explicit upload authorization:
RUNPOD_AUTHORIZED=YES bash pilot/e1/runpod/upload_s3.sh \
  --region EUR-IS-1 \
  --endpoint https://s3api-eur-is-1.runpod.io/ \
  --volume-id NETWORK_VOLUME_ID \
  --profile runpod-volume --seal /absolute/repo/evidence/E1/reduced_predictability/seal_runpod_profiling.json \
  --execute
```

`upload_s3.sh` uses individual `aws s3 cp` operations so no unlisted local file
can enter the volume. AWS CLI automatically uses multipart upload for the
439 MB compressed payload. `sync.sh` is the resumable rsync/SSH fallback and
uses the same explicit allowlist; it never syncs the bundle directory.

Official references:

- <https://docs.runpod.io/storage/s3-api>
- <https://docs.runpod.io/runpodctl/reference/runpodctl-remove-pods>

## Pod bootstrap and first GPU action

No sshd is needed. With the preloaded volume attached, the container start
command is:

```bash
RUNPOD_AUTHORIZED=YES RUNPOD_AUTHORIZED_BY='approved-user' \
RUNPOD_NETWORK_VOLUME_ID='NETWORK_VOLUME_ID' RUNPOD_ACTUAL_USD_PER_HOUR='ACTUAL_PRICE' \
  bash /workspace/staging/e1/bootstrap/pilot/e1/runpod/entrypoint.sh profile
```

It restores the deterministic code snapshot, streams `.tar.zst` through
`libzstd.so.1` using Python `ctypes` (no apt, pip, `zstd` binary, or network),
verifies every extracted member, writes hash markers so later starts reuse both
extractions, runs preflight, then performs the six paired smoke runs. Smoke is
hard-capped at five steps per run and uses four CPU threads. In `profile` mode a
successful smoke is marked once, admission is dry-run first, and the sealed
runner launches exactly the six profiling calibrations one at a time, refreshing
the receipt between runs. Failure stops the chain. The immutable Pod-start epoch
is not reset on re-entry; ledger, state, logs, and outputs remain on `/workspace`.

After smoke, the 2,000-step profiling phase must be launched through the sealed
`runpod_profiling.json`. Its six runs are bounded by the sealed 10,800-second
Pod-lifetime stop, USD 1/hour offer cap, and USD 3 phase cap. The offline seal
does not authorize upload, volume creation, or Pod purchase.

## Pod creation and billing cap

Do **not** deploy yet. Deployment becomes admissible only when all of these are
true: the transport-only manifest and extracted snapshot pass, the final seal
authorizes `runpod-linux-e1-v1`/`runpod_profiling`, a Network Volume exists, an
RTX 4090 offer is at most USD 1/hour, and the user explicitly authorizes upload
and Pod creation.

At that point, translate the sealed stop seconds to the next larger supported
duration and create the Pod with both the attached Network Volume and a platform
timer. Template only (do not run as written):

```bash
runpodctl pod create \
  --name melee-e1-4090 \
  --image 'runpod/pytorch@sha256:3e874356857adfa3e8faa3fd913b65bd127f77a0fe2e489513e7775e1c1e16b1' \
  --gpu-id 'NVIDIA GeForce RTX 4090' --gpu-count 1 \
  --container-disk-in-gb 30 \
  --network-volume-id "$RUNPOD_NETWORK_VOLUME_ID" --volume-mount-path /workspace \
  --stop-after "$SEALED_STOP_AFTER" \
  --docker-args 'bash /workspace/staging/e1/bootstrap/pilot/e1/runpod/entrypoint.sh profile'
```

The guarded equivalent is `pod_create.sh`. Its default is a dry-run and it
rejects an offer above $1/hour, fewer than 4 vCPU/32 GB RAM, a missing/mismatched
S3 preload receipt, an invalid seal, or missing user/volume authorization. Its
fixed provider timer is 3 hours (10,800 seconds), matching the sealed $3 cap.

Choose an offer/template satisfying the CPU/RAM minima before submission; the
documented `pod create` flags do not themselves express those minima. The
`--stop-after` timer is the wall-clock billing safety net. The training runner's
own timeout only kills training and does **not** stop Pod billing. On successful
completion, explicitly run `runpodctl pod stop POD_ID` (or stop it in the
console); retain `--stop-after` for crashes. `--terminate-after` permanently
deletes the Pod and is not used here. A Network Volume remains separately billed
until it is deleted.
