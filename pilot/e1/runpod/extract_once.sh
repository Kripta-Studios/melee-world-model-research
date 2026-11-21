#!/usr/bin/env bash
# Extrae un archive validado una sola vez en volumen persistente.
set -euo pipefail
source "$(dirname "$0")/common.sh"

BUNDLE=/workspace/staging/e1
ARCHIVE=e1_full_trval_data.tar.zst
DEST=/workspace/data
SEAL=$SEAL_DEFAULT
EXECUTE=0
while (($#)); do
  case "$1" in
    --bundle) BUNDLE=$2; shift 2;; --archive) ARCHIVE=$2; shift 2;; --dest) DEST=$2; shift 2;;
    --seal) SEAL=$2; shift 2;; --execute) EXECUTE=1; shift;;
    -h|--help) echo "usage: $0 [--bundle DIR --archive NAME --dest DIR --seal FILE --execute]"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done
MANIFEST="$BUNDLE/bundle_manifest.json"; TAR_PATH="$BUNDLE/$ARCHIVE"
guard verify-manifest --manifest "$MANIFEST" --base-dir "$BUNDLE" >/dev/null
EXPECTED=$(archive_sha_from_manifest "$MANIFEST" "$ARCHIVE")
MEMBER_ARCHIVE=$ARCHIVE
MARKER="$DEST/.${ARCHIVE}.sha256"
if [[ -f $MARKER && $(<"$MARKER") == "$EXPECTED" ]]; then
  guard verify-extracted --manifest "$MANIFEST" --archive "$MEMBER_ARCHIVE" --root "$DEST" >/dev/null
  echo "REUSED: $ARCHIVE already extracted and verified"
  exit 0
fi
if ((!EXECUTE)); then
  echo "DRY_RUN: validate and extract $TAR_PATH into $DEST; marker=$MARKER sha256=$EXPECTED"
  exit 0
fi
require_execution_authority "$SEAL"
need tar; mkdir -p "$DEST"
TMP=$(mktemp -d "$DEST/.e1-extract.XXXXXX")
trap 'rm -rf -- "$TMP"' EXIT
if [[ $ARCHIVE == *.tar.zst ]]; then
  "$PYTHON_BIN" -X utf8 "$RUNPOD_DIR/zstd_decompress.py" "$TAR_PATH" | tar -xf - -C "$TMP"
else
  tar -xf "$TAR_PATH" -C "$TMP"
fi
guard verify-extracted --manifest "$MANIFEST" --archive "$MEMBER_ARCHIVE" --root "$TMP" >/dev/null
shopt -s dotglob nullglob
for item in "$TMP"/*; do
  target="$DEST/$(basename "$item")"
  [[ ! -e $target ]] || die "destination exists with different/no marker: $target"
  mv -- "$item" "$target"
done
printf '%s\n' "$EXPECTED" > "$MARKER"
guard verify-extracted --manifest "$MANIFEST" --archive "$MEMBER_ARCHIVE" --root "$DEST" >/dev/null
echo "EXTRACTED: $ARCHIVE -> $DEST"
