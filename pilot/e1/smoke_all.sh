#!/usr/bin/env bash
# Humo de E1 en GPU con ~20 partidas de train y 6 de val (split A6-split-v1-E1). NO es E1: solo verifica el código
# y mide coste. Hiperparámetros del preregistro (batch 1024, FP32 sin TF32, SDPA MATH, AdamW+OneCycle 1e-3, H=16),
# salvo el número de pasos (300) y el submuestreo de anclas de evaluación (1 de cada 25, igual en suelos y modelos).
# Uso: E0_DATA=D:/melee-data PY=<python con torch> bash pilot/e1/smoke_all.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}; P() { "$PY" -X utf8 "$@"; }
C=${C:-$E0_DATA/cache/e1_smoke}; RR=${RR:-$E0_DATA/e1_runs_smoke}; ST=${ST:-25}; N=${N:-300}
mkdir -p "$RR"
[ -f "$C/index.json" ] || P pilot/e1/build_cache.py --out "$C" --max-train 20 --max-val 6
last() { ls -td "$RR"/$1_* | head -1; }
COMMON="--cache $C --runs-root $RR --max-steps $N --log-every 50 --anchor-stride $ST"
echo "== suelos"; P pilot/e1/floors_e1.py --cache "$C" --anchor-stride $ST --run-dir "$RR/floors"
echo "== q";      P pilot/e1/train.py --arm q --name q_s0 $COMMON
echo "== w0s";    P pilot/e1/train.py --arm w0s --name w0s_s0 --q-run "$(last q_s0)" $COMMON
echo "== direct"; P pilot/e1/train.py --arm w0s_direct --name direct_s0 --label w0s_anc $COMMON
echo "== w1l";    P pilot/e1/train.py --arm w1l --name w1l_s0 $COMMON
echo "== vhat";   P pilot/e1/train.py --arm vhat --name vhat_E0_s0 --label vhat_E0 $COMMON
echo "== bc E0";  P pilot/e1/train.py --arm bc --name bc_E0_s0 --label bc_E0 $COMMON
echo "== bc Erand"; P pilot/e1/train.py --arm bc --name bc_Erand_s0 --label bc_Erand --freeze-encoder $COMMON
echo "== bc E1";  P pilot/e1/train.py --arm bc --name bc_E1_s0 --label bc_E1 --init-encoder "$(last w1l_s0)" --freeze-encoder $COMMON
echo "== bc E1S"; P pilot/e1/train.py --arm bc --name bc_E1S_s0 --label bc_E1S --init-encoder "$(last w0s_s0)" --freeze-encoder $COMMON
echo "== bc E0b"; P pilot/e1/train.py --arm bc --name bc_E0b_s0 --label bc_E0b --match-flops-of "$(last w1l_s0)" $COMMON
echo "== informe"
P pilot/e1/report.py --floors "$RR/floors" --runs "$(last w0s_s0)" --model "w0s@I_full_present_q_mix" --spec g1dyn --out "$RR/report_g1dyn.json"
P pilot/e1/report.py --floors "$RR/floors" --runs "$(last q_s0)" --model "q@I_full" --spec g1q_nll --out "$RR/report_g1q_nll.json"
P pilot/e1/report.py --floors "$RR/floors" --runs "$(last w0s_s0)" --model "w0s@I_full_present_q_mix" --spec commit --out "$RR/report_commit.json"
P pilot/e1/report.py --runs "$(last bc_E1_s0)" --model "bc_E1@I_full" --runs-b "$(last bc_E1S_s0)" --model-b "bc_E1S@I_full" --family q --field stick --h 1 --subset all --metric nll
echo "== E1b"
P pilot/e1/e1b_throughput.py --cache "$C" --bc-run "$(last bc_E0_s0)" --w0s-run "$(last w0s_s0)" --warmup 30 --reps 2 --seconds 3 --out "$RR/e1b_smoke.json"
echo "== FIN"
