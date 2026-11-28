"""T-07 · Esquema de «una fila por partida» (ruta_sota/04_ARNES_DE_JUEGO_Y_DEMORA.md §8) como validador.

`validate_row(row)` devuelve la lista de errores de una fila (vacía si es válida); `validate_rows(rows)` añade las
comprobaciones entre filas (duplicados, `seed = seed_base + game_index` por ejecución, homogeneidad de celda) y
devuelve además los pares rotos (pares 2k/2k+1 sin compañero, con el mismo puerto o con escenarios distintos), que
no invalidan las filas pero se informan (04 §5: `--lanes` distinto de `--games` rompe los pares).

Fuentes de las reglas: fila de la granja `train/farm/run.py` L146-154 (melee-llm f274f930) y 04 §8.

Desviaciones respecto de 04 §8 (documentadas en pilot/e3/README.md):
- `arm` admite además `b_exact_q` y `c`, que son brazos de E3 en 05 §4 y no aparecen en la lista de 04 §8.
- Campos opcionales añadidos: `block` (bloque de confirmación 0..4, 05 §8), `ckpt_id` (identidad del checkpoint
  para EST-R de HP-2, 05 §8) y `cmd_concordance` (concordancia de mandos de la puerta del arnés de A1, 05 §3.2).
- Con `status` distinto de `ok` los campos de resultado pueden ser null (la partida no tiene resultado).
- Cualquier campo desconocido se rechaza (modo estricto, para que una errata no pase en silencio).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict

PHASES = ("sanity", "A0", "A1", "A2", "E3_cribado", "E3_confirmacion", "dolphin")
ARMS = ("a", "a_own", "e_real", "b_exact_persist", "b_exact_imit", "b_exact_q", "b_direct_U", "b_direct_q",
        "b_oracle_L", "c", "d")
DELAY_FORMS = ("action", "observation")
K_RULES = ("R0", "R1", "R2")
STAGES = ("BATTLEFIELD", "FINAL_DESTINATION", "YOSHIS_STORY", "DREAMLAND", "FOUNTAIN_OF_DREAMS", "POKEMON_STADIUM")
BACKENDS = ("farm", "sim", "dolphin_fast", "dolphin_realtime")
STATUSES = ("ok", "error", "void")
SCORES = (0, 0.5, 1)

_INT, _NUM, _STR, _BOOL, _DICT = "int", "num", "str", "bool", "dict"
# campo -> (tipo, admite null, solo resultado: puede ser null si status != ok)
FIELDS = {
    "run_id": (_STR, False, False), "cell_id": (_STR, False, False), "game_index": (_INT, False, False),
    "pair_id": (_INT, False, False), "phase": (_STR, False, False), "arm": (_STR, False, False),
    "delay_D": (_INT, False, False), "delay_form": (_STR, False, False), "own": (_BOOL, False, False),
    "K": (_INT, True, False), "k_rule": (_STR, True, False),
    "a_spec": (_STR, False, False), "b_spec": (_STR, False, False), "a_char": (_STR, False, False),
    "b_char": (_STR, False, False), "a_port": (_INT, False, False), "b_native_delay": (_INT, True, False),
    "stage": (_STR, False, False), "seed": (_INT, False, False), "ucf": (_BOOL, False, False),
    "score": (_NUM, False, True), "stocks_a": (_INT, False, True), "stocks_b": (_INT, False, True),
    "percent_a": (_NUM, False, True), "percent_b": (_NUM, False, True), "stock_margin": (_INT, False, True),
    "frames": (_INT, False, True), "timeout": (_BOOL, False, True),
    "ereal_mismatch_frames": (_INT, True, False), "backend": (_STR, False, False),
    "deadline_ms": (_NUM, True, False), "missed_pct": (_NUM, True, False), "p99_latency_ms": (_NUM, True, False),
    "fallback_counts": (_DICT, True, False), "weights": (_DICT, False, False), "code": (_DICT, False, False),
    "status": (_STR, False, False), "wall_s": (_NUM, False, False), "host": (_STR, False, False),
}
OPTIONAL = {"block": (_INT, True, False), "ckpt_id": (_STR, True, False), "cmd_concordance": (_NUM, True, False)}
ENUMS = {"phase": PHASES, "arm": ARMS, "delay_form": DELAY_FORMS, "k_rule": K_RULES, "stage": STAGES,
         "backend": BACKENDS, "status": STATUSES}
CELL_KEYS = ("phase", "arm", "delay_D", "delay_form", "own", "K", "k_rule", "a_spec", "b_spec", "a_char", "b_char",
             "backend")


class SchemaError(ValueError):
    """Fila o conjunto de filas mal formado."""


def _type_ok(v, t) -> bool:
    if t == _BOOL:
        return isinstance(v, bool)
    if t == _INT:
        return isinstance(v, int) and not isinstance(v, bool)
    if t == _NUM:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if t == _STR:
        return isinstance(v, str) and v != ""
    if t == _DICT:
        return isinstance(v, dict)
    raise AssertionError(t)


def farm_score(stocks_a, stocks_b, percent_a, percent_b) -> float:
    """Desempate de la granja (run.py L149-151): stocks y después el porcentaje más bajo."""
    lead = (stocks_a - stocks_b) or (percent_b - percent_a)
    return 0.5 if lead == 0 else float(lead > 0)


def validate_row(row) -> list:
    """Errores de una fila (lista vacía = válida)."""
    if not isinstance(row, dict):
        return ["la fila no es un objeto JSON"]
    errs = []
    spec = {**FIELDS, **OPTIONAL}
    for k in row:
        if k not in spec:
            errs.append(f"campo desconocido: {k}")
    ok_status = row.get("status") == "ok"
    for k, (t, nullable, outcome) in spec.items():
        if k not in row:
            if k not in OPTIONAL:
                errs.append(f"falta el campo {k}")
            continue
        v = row[k]
        if v is None:
            if not (nullable or (outcome and not ok_status)):
                errs.append(f"{k} no admite null")
            continue
        if not _type_ok(v, t):
            errs.append(f"{k}: tipo inválido ({type(v).__name__}, se esperaba {t})")
            continue
        if k in ENUMS and v not in ENUMS[k]:
            errs.append(f"{k}: valor no admitido {v!r}")
    if errs:
        return errs
    # rangos
    for k in ("game_index", "pair_id", "delay_D", "seed", "frames", "ereal_mismatch_frames", "b_native_delay"):
        if row.get(k) is not None and row[k] < 0:
            errs.append(f"{k} negativo")
    if row["K"] is not None and row["K"] < 1:
        errs.append("K < 1")
    if row["a_port"] not in (1, 2):
        errs.append("a_port debe ser 1 o 2 (run.py L79)")
    if row["pair_id"] != row["game_index"] // 2:
        errs.append("pair_id != game_index // 2 (04 §8)")
    for k in ("wall_s", "deadline_ms", "missed_pct", "p99_latency_ms", "percent_a", "percent_b"):
        if row.get(k) is not None and row[k] < 0:
            errs.append(f"{k} negativo")
    if row.get("missed_pct") is not None and row["missed_pct"] > 100:
        errs.append("missed_pct > 100")
    if row.get("cmd_concordance") is not None and not 0 <= row["cmd_concordance"] <= 1:
        errs.append("cmd_concordance fuera de [0, 1]")
    if row.get("block") is not None and row["block"] < 0:
        errs.append("block negativo")
    # coherencia de brazo
    if row["arm"] == "a_own" and not row["own"]:
        errs.append("arm a_own exige own = true")
    if row["arm"] == "a" and row["own"]:
        errs.append("arm a exige own = false")
    if row["arm"] == "d" and row["delay_D"] != 0:
        errs.append("arm d exige delay_D = 0")
    if row["arm"] == "e_real" and row["ereal_mismatch_frames"] is None:
        errs.append("arm e_real exige ereal_mismatch_frames")
    if row["arm"] != "e_real" and row["ereal_mismatch_frames"] is not None:
        errs.append("ereal_mismatch_frames solo existe en e_real (04 §8)")
    if row["k_rule"] is not None and row["K"] is None:
        errs.append("k_rule sin K")
    # resultado
    if ok_status:
        for k in ("stocks_a", "stocks_b"):
            if not 0 <= row[k] <= 4:
                errs.append(f"{k} fuera de 0..4 (reglas a 4 stocks, 05 §2)")
        if row["score"] not in SCORES:
            errs.append("score debe ser 0, 0,5 o 1")
        if row["stock_margin"] != row["stocks_a"] - row["stocks_b"]:
            errs.append("stock_margin != stocks_a - stocks_b")
        elif row["score"] in SCORES and row["score"] != farm_score(row["stocks_a"], row["stocks_b"],
                                                                     row["percent_a"], row["percent_b"]):
            errs.append("score incoherente con stocks y porcentaje (run.py L149-151)")
    return errs


def validate_rows(rows) -> dict:
    """Valida todas las filas y las relaciones entre ellas. Lanza SchemaError si alguna fila o regla falla.

    Devuelve {'n': ..., 'broken_pairs': [...], 'seed_base': {run_id: base}}."""
    errs = []
    for i, r in enumerate(rows):
        e = validate_row(r)
        errs += [f"fila {i}: {m}" for m in e]
    if errs:
        raise SchemaError("; ".join(errs[:20]) + (f" (+{len(errs) - 20})" if len(errs) > 20 else ""))
    seen, base, cells = set(), {}, {}
    for i, r in enumerate(rows):
        key = (r["cell_id"], r["game_index"])
        if key in seen:
            errs.append(f"fila {i}: partida duplicada en la celda {r['cell_id']} (game_index {r['game_index']})")
        seen.add(key)
        b = r["seed"] - r["game_index"]
        if base.setdefault(r["run_id"], b) != b:
            errs.append(f"fila {i}: seed - game_index no es constante en la ejecución {r['run_id']} (04 §8)")
        sig = tuple(r[k] for k in CELL_KEYS)
        if cells.setdefault(r["cell_id"], sig) != sig:
            errs.append(f"fila {i}: la celda {r['cell_id']} mezcla configuraciones")
    if errs:
        raise SchemaError("; ".join(errs[:20]))
    pairs = defaultdict(list)
    for r in rows:
        pairs[(r["cell_id"], r["pair_id"])].append(r)
    broken = []
    for (cell, pid), rs in sorted(pairs.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        why = None
        if len(rs) == 1:
            why = "sin compañero"
        elif rs[0]["stage"] != rs[1]["stage"]:
            why = "escenarios distintos"
        elif rs[0]["a_port"] == rs[1]["a_port"]:
            why = "mismo puerto"
        if why:
            broken.append(dict(cell_id=cell, pair_id=pid, reason=why))
    return dict(n=len(rows), broken_pairs=broken, seed_base=base)


def read_jsonl(path) -> list:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise SchemaError(f"{path}:{lineno}: JSON inválido") from exc
    return rows
