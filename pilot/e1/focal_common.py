"""Utilidades comunes del evaluador focal reanudable de E1 (T-11; diseño de ruta_sota/07 §3).

Contiene solo piezas sin estado y sin GPU:
- hashes canónicos (SHA-256 de ficheros, de bytes y de JSON canónico);
- escritura atómica (temporal en el mismo directorio + ``os.replace``) y ``.npz`` deterministas byte a byte;
- guarda anti-test: el split de cada partida se recalcula por hash (``e1common.assert_split_allowed``) y se
  rechaza cualquier ruta de la reserva independiente. **No** se lee ``splits.jsonl`` (contiene metadatos del
  test A6 retirado) ni nada de ``e1_independent_test``;
- regla de anclas por hash, partición de val en V_a/V_b (02 §6.0, 06 §4.2) y semillas por unidad.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import e1common as E  # noqa: E402

PLAN_SCHEMA = "E1-focal-eval-plan-v1"
UNIT_SCHEMA = "E1-focal-eval-unit-v1"
AGG_SCHEMA = "E1-focal-eval-aggregate-v1"
PROJECT_SEED = 20261121
BOOT_REPS = 10_000
VAB_CUT = 0.6515                       # V_a: bucket < 0,6515; V_b: el resto de val (preregistration.json L358)
VAB_EXPECTED = (163, 170)              # medido por R2 (anexos/R2_comprobacion_val_fracciones_coste.txt)
CANONICAL_INDEX_SHA256 = "9100d56521b025772fe658bbf3982e58ab223b96d05998dc356948774be17de6"
CANONICAL_VOCAB_SHA256 = "ff273845cdd352be7ed9de93c6d3df6ae918095a5fae6e189dcdc3c0c39ddd4c"
DEFAULT_ANCHOR_SALT = "E1-F1-anchor-v1"   # 06 §4.3 punto 5 y §4.5 (07 §3.2 escribe "E1-focal-anchor-v1")
LEGACY_ANCHOR_SALT = "E1-cal-anchor-v1"   # cal_checkpoint_eval.py (exploratorio, h <= 13)
ANCHOR_HIST = E.ANCHOR_HIST               # 16
FORBIDDEN_PATH_PARTS = ("e1_independent_test", "independent_test_opening", "independent_test_seal")
TAU_GRID = tuple([round(0.50 + 0.01 * i, 2) for i in range(50)] + [0.995, 0.999])   # 06 §3.3 (ii-a)

# Ficheros cuyo contenido fija la «versión del código» del plan. Los focal_*.py y las dependencias que
# definen modelos, datos y métricas reutilizadas. Si cambian, el evaluador se niega a correr.
FOCAL_FILES = ("focal_common.py", "focal_metrics.py", "focal_metrics_qroute.py", "focal_plan.py",
               "focal_eval.py", "focal_aggregate.py")
DEP_FILES = ("models.py", "data.py", "e1common.py", "evaluate.py", "train.py", "lewm_module.py",
             "cal_checkpoint_eval.py", "predictability_e1.py", "predictability_reliability.py", "q_riskcov.py")
# Dependencias cuyo código EJECUTA la agregación (reductores aparte, que están en focal_metrics.py): e1common
# (guarda), predictability_reliability.bootstrap_cells y cal_checkpoint_eval.paired_summary/aggregate_paired.
AGG_DEP_FILES = ("e1common.py", "cal_checkpoint_eval.py", "predictability_reliability.py", "predictability_e1.py",
                 "q_riskcov.py")


def code_drift(sealed: dict, now: dict | None = None) -> list[str]:
    """Ficheros cuyo SHA-256 actual difiere del sellado en el plan."""
    now = now or code_fingerprint()
    return sorted(n for n, s in now["files"].items() if sealed["files"].get(n) != s)


def check_code(sealed: dict, scope: str = "eval") -> list[str]:
    """``eval``: exige todos los ficheros del sello (focal + dependencias). ``aggregate``: exige los focal_*.py y las
    dependencias que ejecuta la agregación; devuelve (sin fallar) la deriva de las demás, que se registra."""
    drift = code_drift(sealed)
    required = set(FOCAL_FILES) | (set(DEP_FILES) if scope == "eval" else set(AGG_DEP_FILES))
    bad = [n for n in drift if n in required]
    if bad:
        raise PlanMismatch(f"el código cambió desde el sello ({scope}): {bad}")
    return drift


class PlanMismatch(RuntimeError):
    """El plan, un checkpoint, la caché o el código no coinciden con su hash sellado."""


# ---------------------------------------------------------------- hashes
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj) -> bytes:
    """JSON canónico: claves ordenadas, sin espacios superfluos, UTF-8, sin NaN. Base de todos los hashes."""
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=1,
                       default=_json_default) + "\n").encode("utf-8")


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"no serializable: {type(o)}")


def code_fingerprint(here: str = HERE) -> dict:
    """SHA-256 por fichero de código y dos resúmenes (focal y dependencias)."""
    files = {}
    for name in FOCAL_FILES + DEP_FILES:
        path = os.path.join(here, name)
        files[name] = sha256_file(path) if os.path.exists(path) else None
    focal = sha256_text("|".join(f"{n}:{files[n]}" for n in FOCAL_FILES))
    deps = sha256_text("|".join(f"{n}:{files[n]}" for n in DEP_FILES))
    return dict(focal_sha256=focal, deps_sha256=deps, files=files)


# ---------------------------------------------------------------- escritura atómica y npz deterministas
def atomic_write_bytes(path: str, data: bytes) -> None:
    """Escribe a ``path.tmp-<pid>`` en el mismo directorio, fsync y ``os.replace`` (atómico en NTFS/POSIX)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: str, obj) -> str:
    data = canonical_json(obj)
    atomic_write_bytes(path, data)
    return sha256_bytes(data)


def npz_bytes(arrays: dict) -> bytes:
    """``.npz`` sin compresión con claves ordenadas y fecha fija: mismos arrays -> mismos bytes.

    ``np.savez`` sella cada miembro con la hora actual, así que dos ejecuciones idénticas darían ficheros distintos.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(arrays):
            arr = np.ascontiguousarray(arrays[key])
            if arr.dtype == object:
                raise TypeError(f"{key}: dtype object no admitido")
            member = io.BytesIO()
            np.lib.format.write_array(member, arr, allow_pickle=False)
            info = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o600 << 16
            zf.writestr(info, member.getvalue())
    return buf.getvalue()


def load_npz_bytes(data: bytes) -> dict:
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- guarda anti-test
def guard_path(path) -> None:
    """Rechaza cualquier ruta que apunte a la reserva independiente o a su registro de apertura."""
    if path is None:
        return
    norm = os.path.normcase(os.path.abspath(str(path))).replace("\\", "/")
    for part in FORBIDDEN_PATH_PARTS:
        if part in norm:
            raise E.TestSplitAccess(f"ruta prohibida para el evaluador focal: {path}")


def guard_games(games: list[dict], require_split: str | None = None) -> None:
    """Guarda anti-test: recalcula el split por hash (no se fía del índice) y rechaza test.

    ``e1common.assert_split_allowed`` se llama sin filas de ``splits.jsonl`` (``split_rows=None``) para no leer
    metadatos de test; la comprobación decisiva, el split recalculado por hash, es la misma.
    """
    for g in games:
        exp = E.expected_split(g["sha1"])
        if exp not in E.ALLOWED:
            raise E.TestSplitAccess(f"partida de test en el evaluador focal: {g['sha1']}")
    E.assert_split_allowed(games, allow_test=False, split_rows=None)
    if require_split is not None:
        bad = [g["sha1"] for g in games if g["split"] != require_split]
        if bad:
            raise ValueError(f"{len(bad)} partidas fuera de {require_split}: {bad[:3]}")


def bucket(sha1: str) -> float:
    return E.SP.bucket(sha1)


def val_half(sha1: str) -> str:
    """'A' (V_a: calibración del umbral) o 'B' (V_b: evaluación). Solo tiene sentido para partidas de val."""
    if E.expected_split(sha1) != "val":
        raise ValueError(f"{sha1} no es de val")
    return "A" if bucket(sha1) < VAB_CUT else "B"


# ---------------------------------------------------------------- anclas y semillas
def anchor_key(salt: str, sha1: str, f: int) -> str:
    return hashlib.sha256(f"{salt}|{sha1}|{int(f)}".encode("utf-8")).hexdigest()


def select_anchors(sha1: str, n: int, m: int, salt: str = DEFAULT_ANCHOR_SALT, hist: int = ANCHOR_HIST,
                   h_max: int = 19) -> np.ndarray:
    """Anclas f con historia completa (f >= hist-1) y verdad hasta f+h_max dentro de la partida
    (f <= n-1-h_max), paso 1; se ordenan por SHA256(salt|sha1|f), se toman las m primeras y se devuelven en
    orden creciente. Con salt=LEGACY_ANCHOR_SALT y h_max=13 reproduce ``cal_checkpoint_eval.select_anchors``.
    """
    lo, hi = hist - 1, int(n) - 1 - int(h_max)
    if hi < lo:
        raise ValueError(f"{sha1}: partida demasiado corta ({n}) para hist={hist}, h_max={h_max}")
    candidates = range(lo, hi + 1)
    if len(candidates) < m:
        raise ValueError(f"{sha1}: solo {len(candidates)} anclas candidatas; se piden {m}")
    chosen = sorted(candidates, key=lambda f: anchor_key(salt, sha1, f))[:m]
    return np.asarray(sorted(chosen), dtype=np.int64)


def derive_seed(*parts) -> int:
    """Semilla de 32 bits a partir de SHA-256 de las partes (07 §3.1, principio 5)."""
    return int(sha256_text("|".join(str(p) for p in parts))[:8], 16)


def unit_seed(plan_seed: int, ckpt_shas: list[str], sha1: str, eval_id: str, block: int) -> int:
    return derive_seed(plan_seed, "+".join(ckpt_shas), sha1, eval_id, int(block))
