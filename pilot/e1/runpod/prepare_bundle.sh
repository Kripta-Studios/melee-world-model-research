#!/usr/bin/env bash
# Validación/preparación local. No crea Pod ni transfiere datos.
set -euo pipefail
source "$(dirname "$0")/common.sh"

BASE_CACHE=${E0_DATA:+$E0_DATA/cache/e1_v1_trval}
PROJECTILE_CACHE=${E0_DATA:+$E0_DATA/cache/e1_v1_trval_items}
OUT=${E0_DATA:+$E0_DATA/runpod_bundle}
CONTRACT=$CONTRACT_DEFAULT
BUILD=0
while (($#)); do
  case "$1" in
    --base-cache) BASE_CACHE=$2; shift 2;;
    --projectile-cache) PROJECTILE_CACHE=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --contract) CONTRACT=$2; shift 2;;
    --build-data) BUILD=1; shift;;
    -h|--help) echo "usage: $0 --base-cache DIR --projectile-cache DIR --out DIR [--build-data]"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done
[[ -n ${BASE_CACHE:-} && -n ${PROJECTILE_CACHE:-} && -n ${OUT:-} ]] || die "cache/projectile/out required"
guard validate-payload --cache "$BASE_CACHE" --projectiles "$PROJECTILE_CACHE/projectiles.npy" \
  --contract "$CONTRACT"
if ((BUILD)); then
  "$PYTHON_BIN" -X utf8 "$RUNPOD_DIR/prepare_data.py" --base-cache "$BASE_CACHE" \
    --projectile-cache "$PROJECTILE_CACHE" --out "$OUT"
else
  echo "CHECK_ONLY: payload valid; add --build-data to create the local data archive"
fi
