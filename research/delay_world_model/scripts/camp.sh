#!/usr/bin/env bash
set -euo pipefail
cd "$DWM"
[[ $# == 2 ]] || exit 2
bash scripts/check_env.sh
if [[ $1 == --prepare && $2 =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
    "$PY" -m dwm.farm.campaign build --exp "$2"
    "$PY" -m dwm.eval.prereg build --exp "$2"
    exit 0
fi
[[ $1 =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ && $2 =~ ^[1-9][0-9]*$ ]] || exit 2
id=$1
jobs=$2
if [[ $id == F0-smoke || $id == F0-profile || $id == F0-smoke-WSL1 || $id == F0-profile-WSL1 ]]; then
    [[ $jobs == 1 ]] || { echo "one job required for technical campaigns" >&2; exit 2; }
fi
dest="$DWM_EXP/$id"
"$PY" -m dwm.registry.access check --phase "$id"
(cd "$dest" && sha256sum --strict -c contract.sha256 && sha256sum --strict -c PREREG.sha256)
"$PY" -m dwm.eval.prereg verify --exp "$id"
"$PY" -m dwm.registry.gates check --exp "$id"
bash scripts/mem_guard.sh --jobs "$jobs" --auto
state=$("$PY" -m dwm.farm.supervisor status --exp "$id" --state-only)
case "$state" in
    new|interrupted) bash scripts/launch_bg.sh "$id" "$jobs" ;;
    running|complete) ;;
    *) echo "campaign cannot be resumed: $state" >&2; exit 1 ;;
esac
"$PY" -m dwm.farm.supervisor wait --exp "$id"
"$PY" -m dwm.farm.supervisor verify --exp "$id"
"$PY" -m dwm.farm.supervisor collect --exp "$id" --out "$DWM_RUNS/$id/rows.jsonl"
bash scripts/pull_results.sh "$id"
"$PY" -m dwm.eval.analyze --rows "$dest/rows.jsonl" --prereg "$dest/prereg.json" --out "$dest/analysis.json"
"$PY" -m dwm.registry.report build --exp "$id"
"$PY" -m dwm.registry.report check --exp "$id"
