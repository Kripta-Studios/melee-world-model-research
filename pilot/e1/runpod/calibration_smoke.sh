#!/usr/bin/env bash
# Smoke GPU pareado base+alternativa; imprime comandos salvo --execute.
set -euo pipefail
source "$(dirname "$0")/common.sh"

REPO=/workspace/src/melee-world-model-research; CACHE=/workspace/data/e1_full_trval
PROJECTILES=/workspace/data/e1_full_trval_projectiles/projectiles.npy
RUNS=/workspace/runs/e1/calibration_smoke; RECEIPT=/workspace/runpod/preflight_receipt.json
SEAL=$SEAL_DEFAULT; FAMILY=all; STEPS=5; EXECUTE=0
while (($#)); do
  case "$1" in
    --repo) REPO=$2; shift 2;; --cache) CACHE=$2; shift 2;; --projectiles) PROJECTILES=$2; shift 2;;
    --runs) RUNS=$2; shift 2;; --receipt) RECEIPT=$2; shift 2;; --seal) SEAL=$2; shift 2;;
    --family) FAMILY=$2; shift 2;; --steps) STEPS=$2; shift 2;; --execute) EXECUTE=1; shift;;
    -h|--help) echo "usage: $0 [--family q|w0s_ar|w1l|all --steps N] [--execute]"; exit 0;;
    *) die "unknown argument: $1";;
  esac
done
[[ $STEPS =~ ^[1-9][0-9]*$ ]] || die "steps must be positive"
((STEPS <= 5)) || die "calibration smoke is capped at 5 steps; use the sealed profiling plan for 2000-step CAL"
case "$FAMILY" in q) FAMILIES=(q);; w0s_ar) FAMILIES=(w0s_ar);; w1l) FAMILIES=(w1l);;
  all) FAMILIES=(q w0s_ar w1l);; *) die "unknown family: $FAMILY";; esac
for family in "${FAMILIES[@]}"; do
 for architecture in base prereg16_items; do
  if [[ $architecture == base ]]; then
    case "$family" in q) config="$REPO/pilot/e1/configs/q.json";;
      w0s_ar) config="$REPO/pilot/e1/configs/w0s_ar_reduced.json";;
      w1l) config="$REPO/pilot/e1/configs/w1l_reduced.json";; esac
  else config="$REPO/pilot/e1/configs/${family}_prereg16.json"; fi
  name="runpod_smoke_${family}_${architecture}"
  cmd=("$PYTHON_BIN" -X utf8 "$REPO/pilot/e1/train.py" --config "$config" --cache "$CACHE"
       --runs-root "$RUNS" --name "$name" --label "$name" --seed 0 --max-steps "$STEPS" --batch 1024
       --precision fp32 --attn math --data-device cpu --threads 4 --anchor-stride 4 --no-eval)
  if [[ $architecture == prereg16_items ]]; then cmd+=(--projectiles "$PROJECTILES"); fi
  printf 'PLAN '; printf '%q ' "${cmd[@]}"; printf '\n'
  if ((EXECUTE)); then
    require_execution_authority "$SEAL"
    guard verify-receipt --receipt "$RECEIPT" --max-age-seconds 3600 >/dev/null
    [[ -f $config ]] || die "sealed alternative config missing: $config"
    mkdir -p "$RUNS"
    "${cmd[@]}"
  fi
 done
done
