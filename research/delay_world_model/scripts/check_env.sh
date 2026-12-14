#!/usr/bin/env bash
set -euo pipefail
if [[ -v ANTHROPIC_API_KEY ]]; then
    printf 'ANTHROPIC_API_KEY presente\n' >&2
    exit 1
fi
printf 'ANTHROPIC_API_KEY ausente\n'
[[ -x $PY && -d $DWM && -d $MD && -d $DWM_REG && -d $DWM_EXP ]] || { echo "incomplete DWM environment" >&2; exit 1; }
[[ $(realpath -e "$MELEE_LLM_LIVE") == "$G/melee-llm-dwm" ]] || { echo "unsafe MELEE_LLM_LIVE" >&2; exit 1; }
[[ $UV_OFFLINE == 1 && $PYTHONDONTWRITEBYTECODE == 1 ]] || { echo "offline environment required" >&2; exit 1; }
"$PY" -IB -c '
from importlib.metadata import distributions
from importlib.util import find_spec
import sys
forbidden = {"anthropic", "@anthropic-ai/sdk", "@ai-sdk/anthropic"}
present = any((p.name or "").lower() in forbidden for p in distributions()) or find_spec("anthropic") is not None
print("SDK Anthropic", "presente" if present else "ausente")
sys.exit(int(present))
'
