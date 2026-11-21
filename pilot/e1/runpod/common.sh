#!/usr/bin/env bash
set -euo pipefail

EXPECTED_RUNPOD_EXECUTION_PROFILE="runpod-linux-e1-v1"
EXPECTED_RUNPOD_IMAGE="runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
EXPECTED_RUNPOD_IMAGE_INDEX_SHA256="60baa36d3fb6b98fd4f4ece6b96776c83c01a8b7c540e54460ab4d496816141f"
EXPECTED_RUNPOD_IMAGE_AMD64_SHA256="3e874356857adfa3e8faa3fd913b65bd127f77a0fe2e489513e7775e1c1e16b1"
RUNPOD_EXECUTION_PROFILE=${RUNPOD_EXECUTION_PROFILE:-$EXPECTED_RUNPOD_EXECUTION_PROFILE}
RUNPOD_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$RUNPOD_DIR/../../.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}
CONTRACT_DEFAULT="$REPO_ROOT/evidence/E1/reduced_predictability/runpod_profiling_release.json"
SEAL_DEFAULT="$REPO_ROOT/evidence/E1/reduced_predictability/seal_runpod_profiling.json"

die() { printf 'BLOCKED: %s\n' "$*" >&2; exit 2; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing command: $1"; }
guard() { "$PYTHON_BIN" -X utf8 "$RUNPOD_DIR/runpod_bundle.py" "$@"; }

require_execution_authority() {
  local seal=${1:-$SEAL_DEFAULT}
  [[ ${RUNPOD_AUTHORIZED:-} == YES ]] || die "RUNPOD_AUTHORIZED=YES is required"
  [[ -n ${RUNPOD_AUTHORIZED_BY:-} ]] || die "RUNPOD_AUTHORIZED_BY is required"
  [[ ${RUNPOD_NETWORK_VOLUME_ID:-} =~ ^[A-Za-z0-9_-]+$ ]] || die "RUNPOD_NETWORK_VOLUME_ID is required"
  [[ $RUNPOD_EXECUTION_PROFILE == "$EXPECTED_RUNPOD_EXECUTION_PROFILE" ]] ||
    die "wrong execution profile"
  guard verify-seal --repo "$REPO_ROOT" --seal "$seal" >/dev/null
}

require_snapshot_matches_seal() {
  local seal=$1 snapshot=$2 manifest=$3
  [[ -f $seal && -f $snapshot && -f $manifest ]] ||
    die "seal, campaign snapshot and snapshot manifest are required"
  "$PYTHON_BIN" -X utf8 "$REPO_ROOT/pilot/e1/execution_seal.py" verify-seal \
    --seal "$seal" --root "$REPO_ROOT" --manifest "$manifest" --archive "$snapshot" \
    --execution-profile "$EXPECTED_RUNPOD_EXECUTION_PROFILE" --phase runpod_profiling >/dev/null ||
    die "campaign snapshot digest does not match execution seal"
}

archive_sha_from_manifest() {
  local manifest=$1 archive=$2
  "$PYTHON_BIN" - "$manifest" "$archive" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    data = json.load(fh)
rows = [r for r in data.get("archives", []) if r.get("name") == sys.argv[2]]
if len(rows) != 1:
    raise SystemExit(f"archive missing/duplicated in manifest: {sys.argv[2]}")
print(rows[0]["sha256"])
PY
}
