#!/bin/sh
set -eu

ROOT="$HOME/codex/melee-world-model-arm64-probe"
LIVE="$ROOT/melee-llm"
RUNTIME="$ROOT/fox_chunks_ablation_runtime"
OUT="$ROOT/evidence/fox_chunks_weight_decoder_ablation"

export PYTHONPATH="$LIVE/train"
export MELEE_SIM="$ROOT/melee-brute"
export MSL_DATA_DIR="$ROOT/msl-data/raw"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2

check() {
  expected=$1
  file=$2
  actual=$(shasum -a 256 "$file" | awk '{print $1}')
  test "$actual" = "$expected" || { echo "hash mismatch: $file $actual" >&2; exit 1; }
}

check e19d0b63968bcaac96217bbb38ff06e6dbf09665127240f057f00a66311bdd25 "$RUNTIME/ablation/run.py"
check 53aff40ead7c8e2e7fe95d46d16eb391b4ced44c880885d100421d5297124f2a "$RUNTIME/adapter/adapter.py"
check 5df405b77e420a0206c8bccb406e5d4addb08c32ffe9ecc84134c9c726a8734f "$RUNTIME/train/model.py"
check 69e40396948595af30b66c83c301bd04cdede1d69f459077e928a0c307da2952 "$RUNTIME/checkpoints/next_control.pt"
check 9685ed2b57f5f0f0493f0b6b074cb18a16bc106b95570275498bccb302f06fb5 "$RUNTIME/checkpoints/chunk_4_8.pt"
check d9d54a8701d5a7300ac9aad679e2b8a7e2f2fea23da208abdf40d87509629a88 "$RUNTIME/opponent/step25300.pt"

test ! -e "$OUT"
mkdir -p "$OUT"
date -Iseconds > "$OUT/started_at.txt"
"$LIVE/.venv/bin/python" -m py_compile "$RUNTIME/ablation/run.py"
nice -n 10 "$LIVE/.venv/bin/python" "$RUNTIME/ablation/run.py" \
  --next "$RUNTIME/checkpoints/next_control.pt" \
  --chunk "$RUNTIME/checkpoints/chunk_4_8.pt" \
  --opponent "$RUNTIME/opponent/step25300.pt" \
  --prereg "$RUNTIME/ablation/prereg.json" \
  --out "$OUT/result.json" \
  --threads 2 --max-frame 1800 \
  > "$OUT/run.log" 2>&1
date -Iseconds > "$OUT/finished_at.txt"
