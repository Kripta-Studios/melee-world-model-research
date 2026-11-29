#!/usr/bin/env bash
# Paired W1-L seed-1 run. /workspace is the attached Network Volume.
set -Eeuo pipefail
umask 027
BUNDLE=${W1_PAIR_BUNDLE:-/workspace/w1_pair/bundle}
OUT=${W1_PAIR_OUT:-/workspace/w1_pair/results}
SCRATCH=${W1_PAIR_SCRATCH:-/tmp/w1_pair}
mkdir -p "$OUT" "$SCRATCH"
exec > >(tee -a "$OUT/pair.log") 2>&1
finish() {
  status=$?
  printf '{"exit_code":%d,"finished_utc":"%s"}\n' "$status" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/status.json"
  find "$OUT" -type f -print0 | sort -z | xargs -0 sha256sum > "$OUT/results.sha256" || true
  sync
  exit "$status"
}
trap finish EXIT INT TERM

python3 - "$BUNDLE" "$SCRATCH" <<'PY'
import hashlib, json, pathlib, sys, tarfile
b, out = map(pathlib.Path, sys.argv[1:])
m = json.loads((b / "manifest.json").read_text())
for name, rec in m["artifacts"].items():
    p = b / name
    assert p.stat().st_size == rec["bytes"], name
    assert hashlib.file_digest(p.open("rb"), "sha256").hexdigest() == rec["sha256"], name
for name in ("code.tar.gz", "data.tar.gz"):
    with tarfile.open(b / name, mode="r:gz") as tf:
        tf.extractall(out, filter="data")
PY

REPO="$SCRATCH/repo"
CACHE="$SCRATCH/data"
export PYTHONPATH="$REPO:$REPO/pilot/e1:$REPO/pilot/e0:$REPO/pilot/e0/models"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
python3 -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda)'
python3 -m unittest pilot.e1.tests.test_e1.TestNoFutureLeak.test_w1l_action_ablation_keeps_capacity_and_removes_action_information

COMMON=(--arm w1l --config "$REPO/pilot/e1/configs/w1l_reduced.json" --cache "$CACHE"
  --runs-root "$OUT/runs" --seed 1 --max-steps 4883 --batch 1024 --device cuda --data-device cuda
  --threads 4 --log-every 100 --val-every-frac 0.1)

# Platform stopAfter is the outer guard; this inner guard leaves time for hashes
# and durable flushes before RunPod stops the Pod.
timeout --signal=TERM --kill-after=60s 2700s bash -c '
  set -Eeuo pipefail
  python3 -X utf8 "$0/pilot/e1/train.py" "${@:2}" --name w1l_seed1_actions
  python3 -X utf8 "$0/pilot/e1/train.py" "${@:2}" --name w1l_seed1_zero_actions --w1l-no-actions
' "$REPO" _ "${COMMON[@]}"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/PAIR_COMPLETE"
