#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../../.." && pwd)
runtime=${MELEE_LLM_RUNTIME:-"$HOME/melee-data/neutral2_dolphin4/runtime"}
cd "$runtime"
PYTHONPATH="$runtime:$runtime/train" vendor/Faynt-Tournament/.venv/bin/python - "$repo" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "research/fox_chunks/adapter"))
from dolphin_adapter import DolphinPolicyAdapter

out = {}
for arm in ("next_control", "chunk_4_8"):
    path = repo / f"research/fox_chunks/checkpoints/{arm}.pt"
    adapter = DolphinPolicyAdapter(path, arm, 1, 2, device="cpu", threads=1)
    out[arm] = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "metadata_arm": adapter.metadata["arm"],
        "context": adapter.model.config.context,
        "horizons": adapter.model.horizons,
    }
print(json.dumps(out, sort_keys=True))
PY
