#!/usr/bin/env bash
# Restaura el snapshot de código una sola vez y prueba imports/CLI antes de publicarlo.
set -euo pipefail
source "$(dirname "$0")/common.sh"

SNAPSHOT_DIR=/workspace/staging/e1/code
DEST=/workspace/src/melee-world-model-research
SEAL=$SEAL_DEFAULT; EXECUTE=0
while (($#)); do
  case "$1" in
    --snapshot-dir) SNAPSHOT_DIR=$2; shift 2;; --dest) DEST=$2; shift 2;;
    --seal) SEAL=$2; shift 2;; --execute) EXECUTE=1; shift;;
    -h|--help) echo "usage: $0 [--snapshot-dir DIR --dest DIR --seal FILE --execute]"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done
ARCHIVE="$SNAPSHOT_DIR/campaign_snapshot.tar"; MANIFEST="$SNAPSHOT_DIR/manifest.json"
"$PYTHON_BIN" -X utf8 "$REPO_ROOT/pilot/e1/execution_seal.py" verify-snapshot \
  --archive "$ARCHIVE" --manifest "$MANIFEST" >/dev/null
SHA=$(sha256sum "$ARCHIVE" | awk '{print $1}'); MARKER="$DEST/.campaign-snapshot.sha256"
if [[ -f $MARKER && $(<"$MARKER") == "$SHA" ]]; then
  [[ -f $DEST/campaign_snapshot.tar ]] || die "restored checkout lacks runner snapshot identity"
  [[ $(sha256sum "$DEST/campaign_snapshot.tar" | awk '{print $1}') == "$SHA" ]] ||
    die "runner snapshot identity changed"
  "$PYTHON_BIN" -X utf8 "$DEST/pilot/e1/train.py" --help >/dev/null
  echo "REUSED: code snapshot already restored and import-checked"
  exit 0
fi
if ((!EXECUTE)); then echo "DRY_RUN: restore $ARCHIVE -> $DEST sha256=$SHA"; exit 0; fi
[[ ${RUNPOD_AUTHORIZED:-} == YES ]] || die "RUNPOD_AUTHORIZED=YES is required"
[[ $RUNPOD_EXECUTION_PROFILE == "$EXPECTED_RUNPOD_EXECUTION_PROFILE" ]] || die "wrong execution profile"
[[ ! -e $DEST ]] || die "destination exists with different/no marker: $DEST"
mkdir -p "$(dirname "$DEST")"
TMP=$(mktemp -d "$(dirname "$DEST")/.e1-code.XXXXXX")
trap 'rm -rf -- "$TMP"' EXIT
tar -xf "$ARCHIVE" -C "$TMP"
"$PYTHON_BIN" -X utf8 "$REPO_ROOT/pilot/e1/execution_seal.py" verify-seal --seal "$SEAL" \
  --root "$TMP" --manifest "$MANIFEST" --archive "$ARCHIVE" \
  --execution-profile "$RUNPOD_EXECUTION_PROFILE" --phase runpod_profiling >/dev/null
"$PYTHON_BIN" -X utf8 "$TMP/pilot/e1/train.py" --help >/dev/null
# The runner's no-.git checkout guard resolves seal.snapshot.path relative to
# --seal-root. Preserve the already verified archive as that immutable identity.
cp -- "$ARCHIVE" "$TMP/campaign_snapshot.tar"
[[ $(sha256sum "$TMP/campaign_snapshot.tar" | awk '{print $1}') == "$SHA" ]] ||
  die "copied runner snapshot identity changed"
printf '%s\n' "$SHA" > "$TMP/.campaign-snapshot.sha256"
mv -- "$TMP" "$DEST"
trap - EXIT
echo "EXTRACTED: code snapshot -> $DEST"
