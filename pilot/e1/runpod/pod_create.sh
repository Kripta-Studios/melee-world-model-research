#!/usr/bin/env bash
# Guarded RunPod creation command. Prints only unless --execute is explicitly authorized.
set -euo pipefail
source "$(dirname "$0")/common.sh"

VOLUME=${RUNPOD_NETWORK_VOLUME_ID:-}; AUTHORIZED_BY=${RUNPOD_AUTHORIZED_BY:-}
PRICE=${RUNPOD_ACTUAL_USD_PER_HOUR:-}; VCPU=0; RAM_GB=0; RECEIPT=; SEAL=$SEAL_DEFAULT; EXECUTE=0
while (($#)); do
  case "$1" in
    --volume-id) VOLUME=$2; shift 2;; --authorized-by) AUTHORIZED_BY=$2; shift 2;;
    --actual-usd-per-hour) PRICE=$2; shift 2;; --offer-vcpu) VCPU=$2; shift 2;;
    --offer-ram-gb) RAM_GB=$2; shift 2;; --preload-receipt) RECEIPT=$2; shift 2;;
    --seal) SEAL=$2; shift 2;; --execute) EXECUTE=1; shift;;
    -h|--help) echo "usage: $0 --volume-id ID --authorized-by USER --actual-usd-per-hour USD --offer-vcpu N --offer-ram-gb N --preload-receipt FILE [--seal FILE --execute]"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done
[[ $VOLUME =~ ^[A-Za-z0-9_-]+$ ]] || die "network volume ID is invalid"
[[ $AUTHORIZED_BY =~ ^[A-Za-z0-9._@-]+$ ]] || die "authorized user is invalid"
[[ $VCPU =~ ^[0-9]+$ && $RAM_GB =~ ^[0-9]+$ ]] || die "offer CPU/RAM must be integers"
((VCPU >= 4 && RAM_GB >= 32)) || die "offer must provide at least 4 vCPU and 32 GB RAM"
"$PYTHON_BIN" - "$PRICE" <<'PY'
import sys
price = float(sys.argv[1])
if not 0 < price <= 1.0:
    raise SystemExit("BLOCKED: offer must cost >0 and <=1 USD/hour")
PY
[[ -f $RECEIPT ]] || die "successful S3 preload receipt is required"
"$PYTHON_BIN" - "$RECEIPT" "$VOLUME" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh: value = json.load(fh)
if value.get("schema") != "E1-runpod-s3-preload-v1" or value.get("status") != "PASS":
    raise SystemExit("BLOCKED: invalid S3 preload receipt")
if value.get("network_volume_id") != sys.argv[2]:
    raise SystemExit("BLOCKED: preload receipt belongs to another volume")
PY
ENV_JSON=$("$PYTHON_BIN" - "$VOLUME" "$AUTHORIZED_BY" "$PRICE" <<'PY'
import json, sys
print(json.dumps({"RUNPOD_AUTHORIZED":"YES", "RUNPOD_NETWORK_VOLUME_ID":sys.argv[1],
 "RUNPOD_AUTHORIZED_BY":sys.argv[2], "RUNPOD_ACTUAL_USD_PER_HOUR":sys.argv[3],
 "RUNPOD_EXECUTION_PROFILE":"runpod-linux-e1-v1"}, separators=(",", ":")))
PY
)
CMD=(runpodctl pod create --name melee-e1-4090
  --image "runpod/pytorch@sha256:$EXPECTED_RUNPOD_IMAGE_AMD64_SHA256"
  --gpu-id "NVIDIA GeForce RTX 4090" --gpu-count 1 --container-disk-in-gb 30
  --network-volume-id "$VOLUME" --volume-mount-path /workspace --stop-after 3h
  --env "$ENV_JSON"
  --docker-args "bash /workspace/staging/e1/bootstrap/pilot/e1/runpod/entrypoint.sh profile")
if ((!EXECUTE)); then printf 'DRY_RUN '; printf '%q ' "${CMD[@]}"; printf '\n'; exit 0; fi
export RUNPOD_NETWORK_VOLUME_ID=$VOLUME RUNPOD_AUTHORIZED_BY=$AUTHORIZED_BY RUNPOD_ACTUAL_USD_PER_HOUR=$PRICE
require_execution_authority "$SEAL"
need runpodctl
"${CMD[@]}"
