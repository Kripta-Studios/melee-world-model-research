#!/usr/bin/env bash
# Container entrypoint for an already populated Network Volume; no sshd required.
set -euo pipefail
BOOT=${RUNPOD_BOOTSTRAP:-/workspace/staging/e1/bootstrap/pilot/e1/runpod}
MODE=${1:-preflight}
export RUNPOD_EXECUTION_PROFILE=${RUNPOD_EXECUTION_PROFILE:-runpod-linux-e1-v1}
BOOT_ROOT=$(cd "$BOOT/../../.." && pwd)
SEAL=${RUNPOD_SEAL:-$BOOT_ROOT/evidence/E1/reduced_predictability/seal_runpod_profiling.json}
BUNDLE=${RUNPOD_BUNDLE_REMOTE:-/workspace/staging/e1/data}
mkdir -p /workspace/runpod
if [[ ! -s /workspace/runpod/pod_started_epoch ]]; then date +%s > /workspace/runpod/pod_started_epoch; fi
mkdir -p /workspace/logs/e1
LOG=/workspace/logs/e1/entrypoint-$(date -u +%Y%m%dT%H%M%SZ).log
exec > >(tee -a "$LOG") 2>&1
echo "entrypoint mode=$MODE utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) log=$LOG"
case "$MODE" in
  preflight)
    bash "$BOOT/extract_code_once.sh" --seal "$SEAL" --execute
    bash /workspace/src/melee-world-model-research/pilot/e1/runpod/extract_once.sh --bundle "$BUNDLE" --seal "$SEAL" --execute
    exec bash /workspace/src/melee-world-model-research/pilot/e1/runpod/preflight.sh --bundle "$BUNDLE" --seal "$SEAL" --write-receipt
    ;;
  smoke)
    bash "$BOOT/extract_code_once.sh" --seal "$SEAL" --execute
    bash /workspace/src/melee-world-model-research/pilot/e1/runpod/extract_once.sh --bundle "$BUNDLE" --seal "$SEAL" --execute
    bash /workspace/src/melee-world-model-research/pilot/e1/runpod/preflight.sh --bundle "$BUNDLE" --seal "$SEAL" --write-receipt
    exec bash /workspace/src/melee-world-model-research/pilot/e1/runpod/calibration_smoke.sh --seal "$SEAL" --execute
    ;;
  profile)
    bash "$BOOT/extract_code_once.sh" --seal "$SEAL" --execute
    bash /workspace/src/melee-world-model-research/pilot/e1/runpod/extract_once.sh --bundle "$BUNDLE" --seal "$SEAL" --execute
    REPO=/workspace/src/melee-world-model-research
    PREFLIGHT="$REPO/pilot/e1/runpod/preflight.sh"
    SMOKE="$REPO/pilot/e1/runpod/calibration_smoke.sh"
    PLAN=${RUNPOD_PLAN:-$REPO/evidence/E1/reduced_predictability/runpod_profiling.json}
    CALIBRATION=${RUNPOD_CALIBRATION:-$REPO/evidence/E1/reduced_predictability/calibration.json}
    CONTRACT=${RUNPOD_CONTRACT:-$REPO/evidence/E1/reduced_predictability/runpod_profiling_release.json}
    STATE=/workspace/runpod/profiling; mkdir -p "$STATE" /workspace/runs/e1
    export PYTHON=${PYTHON:-python3}
    export E1_CACHE=${E1_CACHE:-/workspace/data/e1_full_trval}
    export E1_PROJECTILES=${E1_PROJECTILES:-/workspace/data/e1_full_trval_projectiles/projectiles.npy}
    export E1_RUNS_ROOT=${E1_RUNS_ROOT:-/workspace/runs/e1}
    bash "$PREFLIGHT" --bundle "$BUNDLE" --contract "$CONTRACT" --seal "$SEAL" --write-receipt
    if [[ ! -f $STATE/smoke.PASS ]]; then
      bash "$SMOKE" --seal "$SEAL" --execute
      date -u +%Y-%m-%dT%H:%M:%SZ > "$STATE/smoke.PASS"
    fi
    RUNNER=("$PYTHON" -X utf8 "$REPO/pilot/e1/reduced_campaign_runner.py"
      --plan "$PLAN" --calibration "$CALIBRATION" --contract "$CONTRACT" --seal "$SEAL"
      --seal-root "$REPO" --ledger "$STATE/ledger.jsonl" --summary "$STATE/summary.json")
    "${RUNNER[@]}" # fail-closed admission dry-run before launching anything
    for _run in 1 2 3 4 5 6; do
      bash "$PREFLIGHT" --bundle "$BUNDLE" --contract "$CONTRACT" --seal "$SEAL" --write-receipt
      "${RUNNER[@]}" --launch
    done
    "${RUNNER[@]}"
    date -u +%Y-%m-%dT%H:%M:%SZ > "$STATE/profile.PASS"
    echo "PROFILE_COMPLETE state=$STATE/profile.PASS ledger=$STATE/ledger.jsonl"
    ;;
  *) echo "BLOCKED: mode must be preflight, smoke, or profile" >&2; exit 2;;
esac
