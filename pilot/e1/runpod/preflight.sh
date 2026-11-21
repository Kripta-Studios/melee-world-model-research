#!/usr/bin/env bash
# Verifica host, volumen, CUDA, dependencias, sello y payload. No entrena.
set -euo pipefail
source "$(dirname "$0")/common.sh"

WORKSPACE=/workspace; REPO=/workspace/src/melee-world-model-research
BUNDLE=/workspace/staging/e1/data; CACHE=/workspace/data/e1_full_trval
PROJECTILES=/workspace/data/e1_full_trval_projectiles/projectiles.npy
CONTRACT=$CONTRACT_DEFAULT; SEAL=$SEAL_DEFAULT; RECEIPT=/workspace/runpod/preflight_receipt.json
WRITE=0
while (($#)); do
  case "$1" in
    --workspace) WORKSPACE=$2; shift 2;; --repo) REPO=$2; shift 2;; --bundle) BUNDLE=$2; shift 2;;
    --cache) CACHE=$2; shift 2;; --projectiles) PROJECTILES=$2; shift 2;; --contract) CONTRACT=$2; shift 2;;
    --seal) SEAL=$2; shift 2;; --receipt) RECEIPT=$2; shift 2;; --write-receipt) WRITE=1; shift;;
    -h|--help) echo "usage: $0 [paths...] [--write-receipt]"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done
need nvidia-smi; need "$PYTHON_BIN"; need mountpoint; need df
mountpoint -q "$WORKSPACE" || die "$WORKSPACE is not a persistent mountpoint"
[[ -w $WORKSPACE ]] || die "$WORKSPACE is not writable"
require_execution_authority "$SEAL"
MANIFEST="$BUNDLE/bundle_manifest.json"
guard verify-manifest --manifest "$MANIFEST" --base-dir "$BUNDLE" >/dev/null
guard validate-manifest-contract --manifest "$MANIFEST" --contract "$CONTRACT" >/dev/null
guard verify-extracted --manifest "$MANIFEST" --archive e1_full_trval_data.tar.zst --root /workspace/data >/dev/null
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
[[ $GPU == *"RTX 4090"* ]] || die "expected RTX 4090, got: $GPU"
[[ $(uname -m) == x86_64 ]] || die "image architecture must be linux/amd64"
source /etc/os-release
[[ ${ID:-} == ubuntu && ${VERSION_ID:-} == 24.04 ]] || die "image must be Ubuntu 24.04"
PYVER=$($PYTHON_BIN -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
[[ $PYVER == 3.12 ]] || die "image must provide Python 3.12"
TORCH=$($PYTHON_BIN -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__)')
CUDA=$($PYTHON_BIN -c 'import torch; print(torch.version.cuda)')
[[ $TORCH == 2.9.1* ]] || die "image must provide PyTorch 2.9.1, got: $TORCH"
[[ $CUDA == 12.8* ]] || die "image must provide CUDA 12.8.x, got: $CUDA"
$PYTHON_BIN -c 'import numpy, torch' >/dev/null
$PYTHON_BIN -X utf8 "$REPO/pilot/e1/train.py" --help >/dev/null
FREE=$(df -PB1 "$WORKSPACE" | awk 'NR==2 {print $4}')
(( FREE >= 20000000000 )) || die "less than 20 GB free on persistent volume"
echo "PASS profile=$RUNPOD_EXECUTION_PROFILE image=$EXPECTED_RUNPOD_IMAGE gpu=$GPU driver=$DRIVER torch=$TORCH cuda=$CUDA free_bytes=$FREE"
if ((WRITE)); then
  META=$($PYTHON_BIN -c 'import json,sys; print(json.dumps(dict(gpu=sys.argv[1],driver=sys.argv[2],torch=sys.argv[3],cuda=sys.argv[4],free_bytes=int(sys.argv[5]),image=sys.argv[6],image_index_sha256=sys.argv[7],image_amd64_sha256=sys.argv[8],python=sys.argv[9],os="ubuntu-24.04",arch="linux/amd64")))' "$GPU" "$DRIVER" "$TORCH" "$CUDA" "$FREE" "$EXPECTED_RUNPOD_IMAGE" "$EXPECTED_RUNPOD_IMAGE_INDEX_SHA256" "$EXPECTED_RUNPOD_IMAGE_AMD64_SHA256" "$PYVER")
  guard create-receipt --output "$RECEIPT" --metadata-json "$META" \
    --checks-json '{"persistent_mount":true,"image_profile":true,"cuda":true,"dependencies":true,"payload":true,"seal":true}' >/dev/null
  echo "receipt=$RECEIPT sha256=$(sha256sum "$RECEIPT" | awk '{print $1}')"
fi
