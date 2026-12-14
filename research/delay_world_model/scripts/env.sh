#!/usr/bin/env bash
# Source this file in a bash shell. Keep caller flags unchanged.
export G="$HOME/melee-farm"
export DWM="$G/dwm-code" MD="$G/melee-llm-dwm"
export DWM_REG="$G/w/research/delay_world_model/registry" DWM_EXP="$G/w/research/delay_world_model/experiments"
export DWM_DATA="$G/dwm-data" DWM_CKPT="$G/dwm-ckpt" DWM_RUNS="$G/dwm-runs" DWM_SIMLOG_DIR="$G/dwm-simlog"
export MELEE_SIM="$G/melee-brute" MSL_DATA_DIR="$G/msl-data"
export MELEE_LLM_LIVE="$MD" DWM_RL_RUNS="$G/dwm-live/data/train/runs"
export FARM_PHILLIP_BATCHED="$G/dwm-phillip-batched"
export E0_DATA=/mnt/d/melee-data
export PYTHONPATH="$DWM:$MD/train:$MD:$MELEE_SIM:$G/w/pilot/e1:$G/dwm-deps"
export DWM_EXTRA_PYTHONPATH="$DWM:$G/w/pilot/e1"
export PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PY="$G/melee-llm/vendor/Faynt-Tournament/.venv/bin/python"
farm() {
    (cd "$MD/train" && bash "$DWM/scripts/mem_guard.sh" --jobs 1 --auto &&
        "$PY" -m farm.run --dwm "$@")
}
bash "$DWM/scripts/check_env.sh" || return 1
