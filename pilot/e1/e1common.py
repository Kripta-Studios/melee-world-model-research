"""Utilidades comunes de E1: rutas, split A6-split-v1-E1, guarda anti-test, protocolo de evaluación y directorio de run.

Reutiliza E0 sin modificarlo:
- `pilot/e0/models/common.py` (C): campos, anclas, máscaras de eventos, `assert_no_test` (E0, intacto).
- `pilot/e0/models/metrics.py` (M) y `floors.py` (FL): métricas y suelos idénticos a E0.
- `pilot/e0/splits.py` (SP): `bucket()` y `assign()` para recomputar el split de cada partida.

Protocolo de evaluación de E1 (se aplica al importar este módulo y queda registrado en cada config):
- Horizontes: dinámica = E0 {1,4,7,8,13,16,32} + {6,12,18,19}; q = E0 {1,7,13} + {19} (preregistro).
- Anclas: f con historia completa de ANCHOR_HIST = 16 frames (H común de DESIGN §2.1) y f+32 dentro de la partida.
  Para que suelos y modelos usen las MISMAS anclas se sustituye `C.anchors` por la versión con hist=16 (E0 usaba 8).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(PILOT, ".."))
for _p in (PILOT, os.path.join(PILOT, "e0"), os.path.join(PILOT, "e0", "models")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import portable as _P  # noqa: E402
import common as C  # noqa: E402  (pilot/e0/models/common.py)
import metrics as M  # noqa: E402
import splits as SP  # noqa: E402  (pilot/e0/splits.py)

DATA = os.environ.get("E0_DATA", "/srv/mail/melee-research-data")
PARSED_DIRS_DEFAULT = [os.path.join(DATA, "parsed"), os.path.join(DATA, "e1", "parsed")]
SPLITS_FILES_DEFAULT = [os.path.join(REPO, "evidence", "E0", "splits.jsonl"),
                        os.path.join(REPO, "evidence", "E1", "splits.jsonl")]
CACHE_ROOT = os.path.join(DATA, "cache")
RUNS_ROOT = os.environ.get("E1_RUNS", os.path.join(DATA, "e1_runs"))
TEST_ACCESS_LOG = os.path.join(REPO, "evidence", "E1", "test_access.jsonl")
FROZEN_MODELS = os.path.join(REPO, "evidence", "E1", "frozen_models.sha256")

SPLIT_NAME = "A6-split-v1-E1"
SPLIT_KEY = "split_v1_E1"
SPLIT_THRESH = (0.606, 0.697)          # train < 0.606 <= val < 0.697 <= test (splits.py)
ALLOWED = ("train", "val")             # test solo con --allow-test (final_eval.py)

# ---------------------------------------------------------------- protocolo de evaluación (idéntico a E0 + D)
H_DYN_E0 = list(C.H_DYN)
H_DYN = sorted(set(H_DYN_E0) | {6, 12, 18, 19})   # + D del presente y D+1 = 19 (preregistro)
H_Q = sorted(set(C.H_Q) | {19})        # mando del rival en f+1, f+7, f+13 (E0) y f+19 (preregistro)
D_PRESENT = [6, 12, 18]
ANCHOR_HIST = 16
H_MAX = C.H_MAX                        # 32
_E0_ANCHORS = C.anchors


ANCHOR_STRIDE = 4                      # preregistro E1: evaluación cada 4 frames; igual para suelos y modelos


def anchors(n: int, hist: int = ANCHOR_HIST, h_max: int = H_MAX) -> np.ndarray:
    return _E0_ANCHORS(n, hist, h_max)[::ANCHOR_STRIDE]


def set_anchor_stride(s: int) -> None:
    global ANCHOR_STRIDE
    ANCHOR_STRIDE = int(s)
    PROTOCOL["anchor_stride"] = ANCHOR_STRIDE


C.H_DYN = H_DYN          # floors.fit/evaluate leen C.H_DYN y C.H_Q en tiempo de llamada
C.H_Q = H_Q
C.anchors = anchors      # floors.evaluate y las máscaras usan C.anchors en tiempo de llamada

PROTOCOL = dict(split=SPLIT_NAME, split_key=SPLIT_KEY, h_dyn=H_DYN, h_q=H_Q, d_present=D_PRESENT,
                anchor_hist=ANCHOR_HIST, h_max=H_MAX, metrics="pilot/e0/models/metrics.py (Acc, COLS)",
                event_masks="pilot/e0/models/common.py event_masks", anchor_stride=ANCHOR_STRIDE)


# ---------------------------------------------------------------- split y guarda anti-test
def expected_split(sha1: str) -> str:
    return SP.assign(SP.bucket(sha1), *SPLIT_THRESH)


# Mitades de val de la fase 1 (02 §6.0; 06 §4.2): V_a = bucket ∈ [0,606; 0,6515) y V_b = [0,6515; 0,697). El corte
# es el del diagnóstico de residuo del preregistro (`preregistration.json` L358); no se eligió mirando datos.
VAL_HALF_CUT = 0.6515


def val_half(sha1: str) -> str:
    """'A' (V_a) o 'B' (V_b) para una partida de val. Lanza TestSplitAccess si la partida no es de val."""
    split = expected_split(sha1)
    if split != "val":
        raise TestSplitAccess(f"{sha1} no es de val (split {split}); V_a/V_b solo existen dentro de val")
    return "A" if SP.bucket(sha1) < VAL_HALF_CUT else "B"


def read_split_rows(files=None) -> dict:
    """sha1 -> fila de splits.jsonl (E0 y, si existe, E1). La primera aparición gana; se exige coherencia."""
    out = {}
    for path in files or SPLITS_FILES_DEFAULT:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["sha1"] in out:
                    if out[r["sha1"]][SPLIT_KEY] != r[SPLIT_KEY]:
                        raise TestSplitAccess(f"manifiestos de split incompatibles para {r['sha1']}")
                    continue
                out[r["sha1"]] = r
    return out


class TestSplitAccess(AssertionError):
    """Se intentó leer el split test sin --allow-test."""


def assert_test_unopened(path=None):
    """Bloquea nuevos entrenamientos tras abrir test, sin importar el módulo de holdout."""
    path = path or os.path.join(REPO, "evidence", "E1", "independent_test_opening.json")
    if os.path.exists(path):
        raise TestSplitAccess("el test independiente ya fue abierto; quedan prohibidos nuevos entrenamientos")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_checkpoints(checkpoints: list[str], frozen_file: str = FROZEN_MODELS) -> None:
    """Exige que cada checkpoint exista en el sello y conserve exactamente su contenido."""
    if not checkpoints:
        raise TestSplitAccess("no se indicaron checkpoints para autorizar el acceso a test")
    if not os.path.exists(frozen_file):
        raise TestSplitAccess(f"falta {frozen_file}: congela los checkpoints antes de abrir test")
    ref = {}
    with open(frozen_file, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if line.strip():
                try:
                    digest, path = line.split(None, 1)
                except ValueError as exc:
                    raise ValueError(f"sello mal formado en {frozen_file}:{lineno}") from exc
                if len(digest) != 64 or any(c not in "0123456789abcdefABCDEF" for c in digest):
                    raise ValueError(f"sha256 inválido en {frozen_file}:{lineno}")
                path = os.path.normcase(os.path.abspath(path.strip().lstrip("*")))
                if path in ref:
                    raise ValueError(f"checkpoint duplicado en {frozen_file}:{lineno}: {path}")
                ref[path] = digest.lower()
    for checkpoint in checkpoints:
        path = os.path.normcase(os.path.abspath(checkpoint))
        if path not in ref:
            raise TestSplitAccess(f"{path} no está en {frozen_file}")
        if sha256_file(path) != ref[path]:
            raise TestSplitAccess(f"{path} cambió desde que se congeló")


def log_test_access(context: str, n_games: int, argv=None) -> None:
    os.makedirs(os.path.dirname(TEST_ACCESS_LOG), exist_ok=True)
    rec = dict(utc=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), context=context,
               n_test_games=n_games, argv=list(argv if argv is not None else sys.argv), host=socket.gethostname())
    with open(TEST_ACCESS_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def assert_split_allowed(games: list[dict], allow_test: bool = False, context: str = "",
                         split_rows: dict | None = None) -> None:
    """Guarda anti-test de E1 (equivalente a C.assert_no_test de E0, que sigue intacto).

    1) el split de cada partida se recomputa con el hash del sha1 (no se confía solo en el índice);
    2) si hay filas de splits.jsonl, deben coincidir;
    3) cualquier partida del test A6 anterior lanza TestSplitAccess, incluso con allow_test. La cohorte independiente
       se valida por sello en independent_test.py y nunca pasa por esta rama.
    """
    for g in games:
        exp = expected_split(g["sha1"])
        if g["split"] != exp:
            raise TestSplitAccess(f"split incoherente para {g['sha1']}: {g['split']} != {exp}")
        if split_rows is not None and g["sha1"] in split_rows:
            if split_rows[g["sha1"]][SPLIT_KEY] != exp:
                raise TestSplitAccess(f"manifiesto incoherente para {g['sha1']}")
    bad = [g["sha1"] for g in games if g["split"] not in ALLOWED]
    if bad:
        raise TestSplitAccess(f"{len(bad)} partidas del test A6 retirado: {bad[:3]}")


# ---------------------------------------------------------------- disposición de una fila cruda [.., 2, NC]
CONT = list(C.CONT)                     # 12 continuos (mismo orden que E0)
I_ACT, I_FAC, I_AIR, I_JMP, I_STK, I_HRT = 12, 13, 14, 15, 16, 17
CTRL0 = 18                              # 8 bits, joy_x, joy_y, cstick_x, cstick_y (-80..80), trig_l, trig_r (0..140)
N_CTRL = 14
I_HS = 32                               # hitstun_flag (E0: flags4 & 0x02)
NC = 33
# Contrato experimental de proyectiles para prereg16: cuatro slots slot-major anexados a cada fila base.
ITEM_FIELDS = ("active", "owner", "type", "pos_x", "pos_y", "vel_x", "vel_y")
ITEM_SLOTS = 4
ITEM_DIM = len(ITEM_FIELDS)
ITEM0 = NC
NC_WITH_ITEMS = NC + ITEM_SLOTS * ITEM_DIM
DISC_HEADS = [("facing", I_FAC, 3, 1), ("airborne", I_AIR, 2, 0), ("jumps_left", I_JMP, 7, 0),
              ("stocks", I_STK, 5, 0), ("hurtbox", I_HRT, 3, 0)]   # igual que smoke.py de E0
STAGES = [2, 3, 8, 28, 31, 32]


def raw_rows(v: dict) -> np.ndarray:
    """Campos de la caché (formato E0) -> [n, 2, NC] float32 (misma disposición que smoke.py + hitstun_flag)."""
    n = len(v["pos_x"])
    R = np.zeros((n, 2, NC), np.float32)
    for i, c in enumerate(CONT):
        R[:, :, i] = v[c]
    R[:, :, I_ACT] = v["action"]
    R[:, :, I_FAC] = v["facing"]
    R[:, :, I_AIR] = v["airborne"]
    R[:, :, I_JMP] = v["jumps_left"]
    R[:, :, I_STK] = v["stocks"]
    R[:, :, I_HRT] = v["hurtbox"]
    R[:, :, CTRL0:CTRL0 + 8] = C.button_bits(v["buttons_phys"])
    for j, c in enumerate(["joy_x", "joy_y", "cstick_x", "cstick_y", "trig_l", "trig_r"]):
        R[:, :, CTRL0 + 8 + j] = v[c]
    R[:, :, I_HS] = v["hitstun_flag"]
    return R


# ---------------------------------------------------------------- run dir, config, tiempos
def git_like_hash(paths: list[str]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


def code_hash() -> str:
    files = [os.path.join(HERE, f) for f in os.listdir(HERE) if f.endswith(".py")]
    files += [os.path.join(PILOT, "e0", "models", f) for f in ("common.py", "metrics.py", "floors.py")]
    return git_like_hash(files)


def make_run_dir(name: str, root: str | None = None) -> str:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    d = os.path.join(root or RUNS_ROOT, f"{name}_{stamp}")
    os.makedirs(d, exist_ok=False)
    return d


def env_info(torch_mod=None) -> dict:
    info = dict(python=sys.version.split()[0], platform=platform.platform(), host=socket.gethostname(),
                numpy=np.__version__, code_sha256_16=code_hash())
    if torch_mod is not None:
        info.update(torch=torch_mod.__version__, cuda=torch_mod.version.cuda,
                    cudnn=torch_mod.backends.cudnn.version() if torch_mod.backends.cudnn.is_available() else None)
        if torch_mod.cuda.is_available():
            info["gpu"] = torch_mod.cuda.get_device_name(0)
    try:
        info["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                             "--format=csv,noheader"], capture_output=True, text=True,
                                            timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return info


def dump_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_metric_rows(run_dir: str, acc: "M.Acc", pg: "M.Acc", kind_of, prefix: str = "metrics") -> None:
    """Escribe las filas con el MISMO formato que E0 (metrics.COLS); el por-partida lleva subset@gid."""
    M.write_rows(os.path.join(run_dir, f"{prefix}.csv"), acc.rows(kind_of))
    pgr = []
    for k, r in zip(sorted(pg.d, key=lambda k: tuple(map(str, k))), pg.rows(kind_of)):
        r["subset"] = f"{r['subset']}@{k[6]}"
        pgr.append(r)
    M.write_rows(os.path.join(run_dir, f"{prefix}_per_game.csv"), pgr)


def kind_of(field: str) -> str:
    """Igual que floors.kind_of: continuo si está en CONT de E0; el resto es discreto."""
    return "cont" if field in C.CONT else "disc"


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def __call__(self) -> float:
        return time.perf_counter() - self.t0


def peak_rss_mb() -> float:
    return _P.peak_rss_mb()
