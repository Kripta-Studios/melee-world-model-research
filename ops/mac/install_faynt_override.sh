#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
  echo "usage: $0 /absolute/path/to/melee-llm" >&2
  exit 2
fi

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
TARGET=$1
case "$TARGET" in
  /*) ;;
  *) echo "target must be absolute" >&2; exit 2 ;;
esac
test -f "$TARGET/train/farm/faynt.py"
test -x "$TARGET/.venv/bin/python"

mkdir -p "$TARGET/local_overrides"
cp "$HERE/faynt_backend_override.py" "$TARGET/local_overrides/"
SITE=$($TARGET/.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')
cp "$HERE/faynt_backend_override.pth" "$SITE/"
echo "installed local override in $TARGET (upstream sources untouched)"
echo "activate with FARM_FAYNT_DEVICE=cpu or FARM_FAYNT_DEVICE=mps"
