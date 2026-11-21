#!/usr/bin/env bash
# Rsync reanudable hacia almacenamiento ya provisto. Dry-run por defecto.
set -euo pipefail
source "$(dirname "$0")/common.sh"

BUNDLE=${RUNPOD_BUNDLE:-${E0_DATA:+$E0_DATA/runpod_bundle}}
SNAPSHOT_DIR=${RUNPOD_SNAPSHOT_DIR:-$REPO_ROOT/evidence/E1/reduced_predictability/archive_calibration}
HOST=${RUNPOD_SSH_HOST:-}
PORT=${RUNPOD_SSH_PORT:-22}
USER_NAME=${RUNPOD_SSH_USER:-}
REMOTE=${RUNPOD_REMOTE_BUNDLE:-/workspace/staging/e1}
SEAL=$SEAL_DEFAULT
EXECUTE=0
while (($#)); do
  case "$1" in
    --bundle) BUNDLE=$2; shift 2;; --host) HOST=$2; shift 2;; --port) PORT=$2; shift 2;;
    --snapshot-dir) SNAPSHOT_DIR=$2; shift 2;;
    --user) USER_NAME=$2; shift 2;; --remote) REMOTE=$2; shift 2;; --seal) SEAL=$2; shift 2;;
    --execute) EXECUTE=1; shift;;
    -h|--help) echo "usage: $0 --bundle DIR --snapshot-dir DIR --host HOST [--port N --user USER --remote DIR --seal FILE --execute]"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done
[[ -n ${BUNDLE:-} ]] || die "bundle directory required"
[[ $HOST =~ ^[A-Za-z0-9._:-]+$ ]] || die "host is missing or invalid"
[[ $PORT =~ ^[0-9]+$ ]] && ((PORT >= 1 && PORT <= 65535)) || die "port must be 1..65535"
[[ $USER_NAME =~ ^[A-Za-z0-9._-]+$ ]] || die "SSH user is invalid"
[[ $REMOTE =~ ^/[A-Za-z0-9._/-]+$ ]] || die "remote path must be an absolute safe path"
guard verify-manifest --manifest "$BUNDLE/bundle_manifest.json" --base-dir "$BUNDLE" >/dev/null
SNAPSHOT="$SNAPSHOT_DIR/campaign_snapshot.tar"; SNAPSHOT_MANIFEST="$SNAPSHOT_DIR/manifest.json"
[[ -f $SNAPSHOT && -f $SNAPSHOT_MANIFEST ]] || die "campaign snapshot/manifest missing"
"$PYTHON_BIN" -X utf8 "$REPO_ROOT/pilot/e1/execution_seal.py" verify-snapshot \
  --archive "$SNAPSHOT" --manifest "$SNAPSHOT_MANIFEST" >/dev/null
[[ $SEAL == "$REPO_ROOT/"* ]] || die "seal must be inside repository for portable bootstrap"
SEAL_SOURCE="$REPO_ROOT/./${SEAL#"$REPO_ROOT/"}"
DATA_CMD=(rsync -a --info=progress2 --partial --append-verify --protect-args -e "ssh -p $PORT" \
  "$BUNDLE/e1_full_trval_data.tar.zst" "$BUNDLE/bundle_manifest.json" "$BUNDLE/manifest.sha256" \
  "$USER_NAME@$HOST:$REMOTE/data/")
CODE_CMD=(rsync -a --info=progress2 --partial --append-verify --protect-args -e "ssh -p $PORT" \
  "$SNAPSHOT" "$SNAPSHOT_MANIFEST" "$USER_NAME@$HOST:$REMOTE/code/")
BOOT_CMD=(rsync -aR --info=progress2 --partial --append-verify --protect-args -e "ssh -p $PORT" \
  "$REPO_ROOT/./pilot/e1/runpod/common.sh" "$REPO_ROOT/./pilot/e1/runpod/runpod_bundle.py" \
  "$REPO_ROOT/./pilot/e1/runpod/zstd_decompress.py" "$REPO_ROOT/./pilot/e1/runpod/entrypoint.sh" \
  "$REPO_ROOT/./pilot/e1/runpod/extract_once.sh" "$REPO_ROOT/./pilot/e1/runpod/extract_code_once.sh" \
  "$REPO_ROOT/./pilot/e1/runpod/preflight.sh" "$REPO_ROOT/./pilot/e1/runpod/calibration_smoke.sh" \
  "$REPO_ROOT/./pilot/e1/execution_seal.py" "$SEAL_SOURCE" "$USER_NAME@$HOST:$REMOTE/bootstrap/")
if ((!EXECUTE)); then
  printf 'DRY_RUN profile=%s\n' "$RUNPOD_EXECUTION_PROFILE"
  printf '%q ' "${DATA_CMD[@]}"; printf '\n'
  printf '%q ' "${CODE_CMD[@]}"; printf '\n'
  printf '%q ' "${BOOT_CMD[@]}"; printf '\n'
  exit 0
fi
require_execution_authority "$SEAL"
need ssh; need rsync
ssh -p "$PORT" "$USER_NAME@$HOST" "mkdir -p '$REMOTE/data' '$REMOTE/code' '$REMOTE/bootstrap'"
"${DATA_CMD[@]}"
"${CODE_CMD[@]}"
"${BOOT_CMD[@]}"
DATA_SHA=$(archive_sha_from_manifest "$BUNDLE/bundle_manifest.json" e1_full_trval_data.tar.zst)
SNAPSHOT_SHA=$(sha256sum "$SNAPSHOT" | awk '{print $1}')
ssh -p "$PORT" "$USER_NAME@$HOST" "printf '%s  %s\n%s  %s\n' '$DATA_SHA' 'data/e1_full_trval_data.tar.zst' '$SNAPSHOT_SHA' 'code/campaign_snapshot.tar' | (cd '$REMOTE' && sha256sum -c -)"
