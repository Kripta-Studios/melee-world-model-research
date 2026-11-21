#!/usr/bin/env bash
# Preload the explicit E1 allowlist into a RunPod Network Volume. Dry-run by default.
set -euo pipefail
source "$(dirname "$0")/common.sh"

BUNDLE=${RUNPOD_BUNDLE:-${E0_DATA:+$E0_DATA/runpod_bundle}}
SNAPSHOT_DIR=${RUNPOD_SNAPSHOT_DIR:-$REPO_ROOT/evidence/E1/reduced_predictability/archive_runpod_profiling}
PROFILE=${RUNPOD_AWS_PROFILE:-runpod-volume}
REGION=${RUNPOD_S3_REGION:-}
ENDPOINT=${RUNPOD_S3_ENDPOINT:-}
VOLUME=${RUNPOD_NETWORK_VOLUME_ID:-}
PREFIX=${RUNPOD_S3_PREFIX:-staging/e1}
SEAL=$SEAL_DEFAULT; EXECUTE=0
while (($#)); do
  case "$1" in
    --bundle) BUNDLE=$2; shift 2;; --snapshot-dir) SNAPSHOT_DIR=$2; shift 2;;
    --profile) PROFILE=$2; shift 2;; --region) REGION=$2; shift 2;;
    --endpoint) ENDPOINT=$2; shift 2;; --volume-id) VOLUME=$2; shift 2;;
    --prefix) PREFIX=$2; shift 2;; --seal) SEAL=$2; shift 2;; --execute) EXECUTE=1; shift;;
    -h|--help) echo "usage: $0 --bundle DIR --snapshot-dir DIR --region DC --endpoint HTTPS --volume-id ID [--profile NAME --prefix PATH --seal FILE --execute]"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done
[[ $PROFILE =~ ^[A-Za-z0-9._-]+$ ]] || die "AWS profile is invalid"
[[ $REGION =~ ^[A-Za-z0-9-]+$ ]] || die "RunPod datacenter/region is invalid"
[[ $ENDPOINT =~ ^https://s3api-[A-Za-z0-9-]+\.runpod\.io/?$ ]] || die "endpoint must be an official RunPod S3 HTTPS endpoint"
REGION_LOWER=$(printf '%s' "$REGION" | tr '[:upper:]' '[:lower:]')
[[ $ENDPOINT == "https://s3api-$REGION_LOWER.runpod.io" || $ENDPOINT == "https://s3api-$REGION_LOWER.runpod.io/" ]] ||
  die "endpoint does not match the RunPod datacenter/region"
[[ $VOLUME =~ ^[A-Za-z0-9_-]+$ ]] || die "network volume ID is invalid"
[[ $PREFIX =~ ^[A-Za-z0-9._/-]+$ && $PREFIX != /* && $PREFIX != *..* ]] || die "S3 prefix is invalid"
guard verify-manifest --manifest "$BUNDLE/bundle_manifest.json" --base-dir "$BUNDLE" >/dev/null
SNAPSHOT="$SNAPSHOT_DIR/campaign_snapshot.tar"; SNAPSHOT_MANIFEST="$SNAPSHOT_DIR/manifest.json"
[[ -f $SNAPSHOT && -f $SNAPSHOT_MANIFEST ]] || die "campaign snapshot/manifest missing"
"$PYTHON_BIN" -X utf8 "$REPO_ROOT/pilot/e1/execution_seal.py" verify-snapshot \
  --archive "$SNAPSHOT" --manifest "$SNAPSHOT_MANIFEST" >/dev/null
[[ $SEAL == "$REPO_ROOT/"* ]] || die "seal must be inside repository"
require_snapshot_matches_seal "$SEAL" "$SNAPSHOT" "$SNAPSHOT_MANIFEST"
SEAL_REL=${SEAL#"$REPO_ROOT/"}

# Source|destination pairs are the complete upload allowlist. The 5.94 GB raw tar is absent.
declare -a PAIRS=(
  "$BUNDLE/e1_full_trval_data.tar.zst|data/e1_full_trval_data.tar.zst"
  "$BUNDLE/bundle_manifest.json|data/bundle_manifest.json"
  "$BUNDLE/manifest.sha256|data/manifest.sha256"
  "$SNAPSHOT|code/campaign_snapshot.tar"
  "$SNAPSHOT_MANIFEST|code/manifest.json"
  "$REPO_ROOT/pilot/e1/runpod/common.sh|bootstrap/pilot/e1/runpod/common.sh"
  "$REPO_ROOT/pilot/e1/runpod/runpod_bundle.py|bootstrap/pilot/e1/runpod/runpod_bundle.py"
  "$REPO_ROOT/pilot/e1/runpod/zstd_decompress.py|bootstrap/pilot/e1/runpod/zstd_decompress.py"
  "$REPO_ROOT/pilot/e1/runpod/extract_once.sh|bootstrap/pilot/e1/runpod/extract_once.sh"
  "$REPO_ROOT/pilot/e1/runpod/extract_code_once.sh|bootstrap/pilot/e1/runpod/extract_code_once.sh"
  "$REPO_ROOT/pilot/e1/runpod/preflight.sh|bootstrap/pilot/e1/runpod/preflight.sh"
  "$REPO_ROOT/pilot/e1/runpod/calibration_smoke.sh|bootstrap/pilot/e1/runpod/calibration_smoke.sh"
  "$REPO_ROOT/pilot/e1/runpod/entrypoint.sh|bootstrap/pilot/e1/runpod/entrypoint.sh"
  "$REPO_ROOT/pilot/e1/execution_seal.py|bootstrap/pilot/e1/execution_seal.py"
  "$SEAL|bootstrap/$SEAL_REL"
)
for pair in "${PAIRS[@]}"; do [[ -f ${pair%%|*} ]] || die "allowlisted source missing: ${pair%%|*}"; done
if ((EXECUTE)); then
  export RUNPOD_NETWORK_VOLUME_ID=$VOLUME
  require_execution_authority "$SEAL"
  need aws
  aws --profile "$PROFILE" configure list >/dev/null
  export AWS_RETRY_MODE=standard AWS_MAX_ATTEMPTS=10
fi
for pair in "${PAIRS[@]}"; do
  src=${pair%%|*}; rel=${pair#*|}; dest="s3://$VOLUME/$PREFIX/$rel"
  cmd=(aws --profile "$PROFILE" --region "$REGION" --endpoint-url "$ENDPOINT" s3 cp "$src" "$dest" --only-show-errors)
  if ((!EXECUTE)); then printf 'DRY_RUN '; printf '%q ' "${cmd[@]}"; printf '\n'; else "${cmd[@]}"; fi
done
if ((EXECUTE)); then
  aws --profile "$PROFILE" --region "$REGION" --endpoint-url "$ENDPOINT" s3 ls "s3://$VOLUME/$PREFIX/" >/dev/null
  RECEIPT=${RUNPOD_PRELOAD_RECEIPT:-$BUNDLE/s3_upload_receipt.json}
  mkdir -p "$(dirname "$RECEIPT")"
  "$PYTHON_BIN" - "$RECEIPT" "$VOLUME" "$PREFIX" "$BUNDLE/bundle_manifest.json" "$SNAPSHOT" "$SNAPSHOT_MANIFEST" <<'PY'
import datetime, hashlib, json, sys
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()
out, volume, prefix, data_manifest, snapshot, snapshot_manifest = sys.argv[1:]
value = {"schema":"E1-runpod-s3-preload-v1", "status":"PASS", "network_volume_id":volume,
 "prefix":prefix, "generated_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
 "bundle_manifest_sha256":sha(data_manifest), "campaign_snapshot_sha256":sha(snapshot),
 "snapshot_manifest_sha256":sha(snapshot_manifest)}
with open(out, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(value, fh, indent=2, sort_keys=True); fh.write("\n")
PY
  echo "UPLOADED: explicit allowlist -> s3://$VOLUME/$PREFIX (mounted at /workspace/$PREFIX)"
  echo "preload_receipt=$RECEIPT"
fi
