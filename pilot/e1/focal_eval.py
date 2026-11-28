"""Evaluador focal y reanudable de E1 (T-11; ruta_sota/07 §3.1-§3.3).

- Se niega a arrancar si ``plan.json`` no tiene el SHA-256 sellado (``--plan-sha256``), si ``anchors.npz``, la
  caché, el código o un checkpoint no coinciden con el plan, o si aparece cualquier partida o ruta de test.
- Unidad atómica = (evaluación [checkpoints + métrica], partida, bloque de anclas). Cada unidad escribe
  ``units/<eval>__<sha12>/<sha1[:10]>_bNNN.npz`` (determinista) y después su ``.json`` (sha256 del npz, tiempos,
  dispositivo), ambos con temporal + ``os.replace``. El ``.json`` es el marcador de unidad terminada.
- Al arrancar hace inventario: las unidades con npz + json coherentes se saltan; las incompletas se borran y se
  rehacen. Las unidades se procesan en orden lexicográfico y ninguna decisión depende de un resultado.
- Plazo global y por unidad: se termina la unidad en curso y se sale con código 3. Un OOM o un NaN admiten un
  reintento idéntico; si se repite, se detiene esa evaluación (código 4). ``ledger.jsonl`` es append-only.

Uso:
  python -X utf8 pilot/e1/focal_eval.py --root D:/melee-data/e1_runs_dev/focal_x --plan-sha256 <sha>
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import io
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import e1common as E  # noqa: E402
import data as DT  # noqa: E402
import focal_common as FC  # noqa: E402
import focal_metrics as FM  # noqa: E402
import focal_plan as FP  # noqa: E402

EXIT_OK, EXIT_PARTIAL, EXIT_FAILED = 0, 3, 4
CONFIG_KEYS = ("arm", "enc_kind", "seed", "batch", "precision", "attn", "tf32", "total_steps")
CRASH_ENV = "FOCAL_TEST_CRASH_AFTER_NPZ"   # solo pruebas: os._exit tras escribir el npz n-ésimo, antes del json


class FocalNaN(RuntimeError):
    """Una métrica devolvió NaN o infinito."""


# ---------------------------------------------------------------- verificación del plan
def read_plan(root: str, plan_sha256: str, check_code: bool | str = True) -> dict:
    """Lee y valida el plan. Cualquier discrepancia lanza ``PlanMismatch`` o ``TestSplitAccess``."""
    FC.guard_path(root)
    if not plan_sha256 or len(plan_sha256) != 64:
        raise FC.PlanMismatch("falta --plan-sha256 (el sello del plan)")
    with open(os.path.join(root, "plan.json"), "rb") as fh:
        raw = fh.read()
    if FC.sha256_bytes(raw) != plan_sha256.lower():
        raise FC.PlanMismatch("plan.json no coincide con el SHA-256 sellado")
    plan = json.loads(raw.decode("utf-8"))
    if plan.get("schema") != FC.PLAN_SCHEMA or plan.get("contains_test") is not False:
        raise FC.PlanMismatch("esquema de plan desconocido o plan con test")
    with open(os.path.join(root, "anchors.npz"), "rb") as fh:
        blob = fh.read()
    if FC.sha256_bytes(blob) != plan["anchors_sha256"]:
        raise FC.PlanMismatch("anchors.npz no coincide con el plan")
    plan["_anchors"] = FC.load_npz_bytes(blob)
    if check_code:
        plan["_code_drift"] = FC.check_code(plan["code"], "aggregate" if check_code == "aggregate" else "eval")
    E.assert_test_unopened()
    FC.guard_path(plan["cache"]["path"])
    FC.guard_games([dict(sha1=g["sha1"], split=g["split"]) for g in plan["games"]], require_split="val")
    for g in plan["games"]:
        if FC.val_half(g["sha1"]) != g["half"]:
            raise FC.PlanMismatch(f"mitad V_a/V_b incoherente para {g['sha1']}")
    for ck in plan["checkpoints"].values():
        FC.guard_path(ck["path"])
    plain = {k: v for k, v in plan.items() if not k.startswith("_")}
    if FP.enumerate_units(plain) != plan["units"]:
        raise FC.PlanMismatch("la lista de unidades o sus semillas no coinciden con el plan")
    for ev in plan["evaluations"]:
        spec = FM.METRICS.get(ev["metric"])
        if spec is None or spec.version != ev["metric_version"]:
            raise FC.PlanMismatch(f"{ev['id']}: métrica {ev['metric']} ausente o de otra versión")
    return plan


def unit_paths(root: str, unit_id: str) -> tuple[str, str]:
    base = os.path.join(root, "units", *unit_id.split("/"))
    return base + ".npz", base + ".json"


def unit_complete(root: str, plan_sha: str, unit: dict) -> bool:
    npz, js = unit_paths(root, unit["unit_id"])
    if not (os.path.exists(npz) and os.path.exists(js)):
        return False
    try:
        with open(js, encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        return False
    return (meta.get("unit_id") == unit["unit_id"] and meta.get("plan_sha256") == plan_sha
            and meta.get("seed") == unit["seed"] and meta.get("npz_sha256") == FC.sha256_file(npz))


def inventory(root: str, plan: dict, plan_sha: str, clean: bool = True) -> dict:
    """{unit_id: True/False}. Con ``clean`` borra npz/json/temporales de unidades incompletas."""
    state = {}
    for u in plan["units"]:
        ok = unit_complete(root, plan_sha, u)
        state[u["unit_id"]] = ok
        if not ok and clean:
            npz, js = unit_paths(root, u["unit_id"])
            d = os.path.dirname(npz)
            for p in (npz, js):
                if os.path.exists(p):
                    os.remove(p)
            if os.path.isdir(d):
                stem = os.path.basename(npz)[:-4]
                for name in os.listdir(d):
                    if name.startswith(stem) and ".tmp-" in name:
                        os.remove(os.path.join(d, name))
    return state


# ---------------------------------------------------------------- datos y modelos
class Data:
    """Memmaps de la caché train/val (sin ``splits.jsonl``) y Blocks de UNA partida bajo demanda."""

    def __init__(self, plan: dict):
        cache = plan["cache"]["path"]
        FC.guard_path(cache)
        with open(os.path.join(cache, "index.json"), "rb") as fh:
            raw = fh.read()
        if FC.sha256_bytes(raw) != plan["cache"]["index_sha256"]:
            raise FC.PlanMismatch("index.json de la caché no coincide con el plan")
        if FC.sha256_file(os.path.join(cache, "vocab.json")) != plan["cache"]["vocab_sha256"]:
            raise FC.PlanMismatch("vocab.json de la caché no coincide con el plan")
        self.index = json.loads(raw.decode("utf-8"))
        if self.index.get("contains_test") or not set(self.index.get("splits", [])) <= set(E.ALLOWED):
            raise E.TestSplitAccess("caché con test")
        FC.guard_games(self.index["games"])
        self.by_sha = {g["sha1"]: g for g in self.index["games"]}
        self.arrs = {f: np.load(os.path.join(cache, f + ".npy"), mmap_mode="r") for f in DT.C.ALL_FIELDS}
        pj = plan["cache"].get("projectiles")
        if pj:
            FC.guard_path(pj["path"])
            side = os.path.join(os.path.dirname(pj["path"]), "index.json")
            if FC.sha256_file(side) != pj["index_sha256"] or os.path.getsize(pj["path"]) != pj["bytes"]:
                raise FC.PlanMismatch("sidecar de proyectiles distinto del plan")
            arr = np.load(pj["path"], mmap_mode="r")
            if arr.shape != (int(self.index["n_rows"]), E.ITEM_SLOTS, E.ITEM_DIM):
                raise ValueError(f"forma del sidecar incoherente: {arr.shape}")
            self.arrs["projectiles"] = arr
        with open(os.path.join(cache, "vocab.json"), encoding="utf-8") as fh:
            self.voc = json.load(fh)
        self._blk_key, self._blk = None, None

    def block(self, sha1: str) -> DT.Block:
        if self._blk_key != sha1:
            g = self.by_sha[sha1]
            FC.guard_games([g], require_split="val")
            self._blk_key, self._blk = sha1, DT.Block(self.arrs, [g], device="cpu", keep_view=True)
        return self._blk


def load_model_verified(entry: dict, V: DT.Vocab, device: str):
    """Carga estricta desde los MISMOS bytes cuyo SHA-256 se comprueba (sin ventana TOCTOU)."""
    import argparse as _ap
    import train as TR
    FC.guard_path(entry["path"])
    with open(entry["path"], "rb") as fh:
        data = fh.read()
    if FC.sha256_bytes(data) != entry["sha256"]:
        raise FC.PlanMismatch(f"checkpoint distinto del plan: {entry['path']}")
    with open(entry["config_path"], "rb") as fh:
        cfg_raw = fh.read()
    if FC.sha256_bytes(cfg_raw) != entry["config_sha256"]:
        raise FC.PlanMismatch(f"config.json distinto del plan: {entry['config_path']}")
    external = json.loads(cfg_raw.decode("utf-8"))
    ck = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    embedded = ck.get("config")
    if not isinstance(embedded, dict):
        raise ValueError(f"{entry['path']}: checkpoint sin config embebida")
    for key in CONFIG_KEYS:
        if (key in external or key in embedded) and external.get(key) != embedded.get(key):
            raise ValueError(f"{entry['path']}: config externa/embebida difiere en {key}")
    cfg = dict(embedded)
    cfg["device"] = device
    cfg["offsets"] = list(cfg.get("offsets", TR.DEFAULT_OFFSETS))
    args = _ap.Namespace(**cfg)
    zeros, ones = torch.zeros(12), torch.ones(12)
    model = TR.build_model(args, V, zeros, ones, ones, torch.ones(len(args.offsets), 12))
    model.load_state_dict(ck["model"], strict=True)
    if hasattr(model, "copy_bits"):
        model.vocab = V
    return model.to(device).eval()


def mechanical_tables(root: str, plan: dict, data: Data, horizons) -> dict:
    """Tabla E0c por (h, puerto) ajustada en TRAIN (predictability_e1.fit_port), cacheada en ``tables/``."""
    import predictability_e1 as P
    a2i, actions = P._action_map(plan["cache"]["path"])
    out = {"action_to_i": a2i, "_sha": {}}
    tdir = os.path.join(root, "tables")
    for h in sorted({int(x) for x in horizons}):
        for port in (0, 1):
            npz, js = os.path.join(tdir, f"h{h:02d}_p{port}.npz"), os.path.join(tdir, f"h{h:02d}_p{port}.json")
            key = dict(index_sha256=plan["cache"]["index_sha256"], vocab_sha256=plan["cache"]["vocab_sha256"],
                       code=plan["code"]["files"].get("predictability_e1.py"), h=h, port=port)
            table = None
            if os.path.exists(npz) and os.path.exists(js):
                with open(js, encoding="utf-8") as fh:
                    meta = json.load(fh)
                if meta.get("key") == key and meta.get("npz_sha256") == FC.sha256_file(npz):
                    with open(npz, "rb") as fh:
                        table = FC.load_npz_bytes(fh.read())
            if table is None:
                FC.guard_games(data.index["games"])
                table = P.fit_port(data.arrs, data.index["games"], port, h, a2i, len(actions))
                blob = FC.npz_bytes(table)
                FC.atomic_write_bytes(npz, blob)
                FC.atomic_write_json(js, dict(key=key, npz_sha256=FC.sha256_bytes(blob)))
            out[(h, port)] = table
            out["_sha"][f"h{h}_p{port}"] = FC.sha256_file(npz)
    return out


# ---------------------------------------------------------------- ejecución
def _utc():
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")


def _ledger(root: str, **rec):
    rec = dict(utc=_utc(), pid=os.getpid(), **rec)
    with open(os.path.join(root, "ledger.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def validate_rows(rows: dict) -> dict:
    lens = {len(np.asarray(v)) for v in rows.values()}
    if len(lens) != 1:
        raise ValueError(f"columnas de distinta longitud: {sorted(lens)}")
    for k, v in rows.items():
        v = np.asarray(v)
        if v.ndim != 1:
            raise ValueError(f"{k}: se esperan arrays 1-D")
        if v.dtype.kind == "f" and not np.isfinite(v).all():
            raise FocalNaN(f"{k}: NaN o infinito")
    return rows


def _sdpa(name: str):
    if name in (None, "auto"):
        return contextlib.nullcontext()
    import train as TR
    return TR.sdpa_ctx(name)


def run(root: str, plan_sha256: str, device: str | None = None, deadline_s: float | None = None,
        unit_deadline_s: float | None = None, max_units: int | None = None, retries: int = 1) -> int:
    t0 = time.perf_counter()
    import evaluate  # noqa: F401  (se importan ANTES de verificar la huella: el código que corre es el comprobado)
    import train  # noqa: F401
    plan = read_plan(root, plan_sha256)
    rt = plan["runtime"]
    device = device or rt["device"]
    if device != rt["device"]:
        raise FC.PlanMismatch(f"el plan fija device={rt['device']}; se pidió {device}")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA solicitado pero no disponible")
    torch.set_num_threads(int(rt["threads"]))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state = inventory(root, plan, plan_sha256)
    todo = [u for u in plan["units"] if not state[u["unit_id"]]]
    _ledger(root, event="session_start", plan_sha256=plan_sha256, pending=len(todo), total=len(plan["units"]),
            device=device, torch=torch.__version__)
    if not todo:
        return EXIT_OK
    evs = {e["id"]: e for e in plan["evaluations"]}
    games = {g["sha1"]: (i, g) for i, g in enumerate(plan["games"])}
    data = Data(plan)
    V = DT.Vocab(data.voc, device=device)
    models, tables, failed = {}, None, set()
    crash_after = int(os.environ.get(CRASH_ENV, "0") or 0)
    done_now, status = 0, EXIT_OK

    def get_models(ev):
        out = {}
        for role, cid in ev["roles"].items():
            if cid not in models:
                models[cid] = load_model_verified(plan["checkpoints"][cid], V, device)
            out[role] = models[cid]
        return out

    def make_ctx(ev, sha1, block, seed, mdl, tabs):
        aset = plan["anchor_sets"][ev["anchor_set"]]
        gi, g = games[sha1]
        f = plan["_anchors"][f"{ev['anchor_set']}/{sha1}"]
        f = f[block * aset["block"]:(block + 1) * aset["block"]]
        blk = data.block(sha1)
        return FM.UnitContext(game=blk.games[0], gi=gi, blk=blk, f=f, models=mdl, V=V, device=device,
                              params=ev["params"], batch=ev["batch"], hist=aset["hist"], h_max=aset["h_max"],
                              seed=seed, tables=tabs)

    for u in todo:
        ev = evs[u["eval_id"]]
        if ev["id"] in failed:
            continue
        if deadline_s is not None and time.perf_counter() - t0 >= deadline_s:
            _ledger(root, event="deadline", unit=u["unit_id"])
            status = EXIT_PARTIAL
            break
        if max_units is not None and done_now >= max_units:
            status = EXIT_PARTIAL
            break
        spec = FM.METRICS[ev["metric"]]
        _ledger(root, event="unit_start", unit=u["unit_id"])
        attempt, rows = 0, None
        while True:
            u_t0 = time.perf_counter()
            try:
                mdl = get_models(ev)
                if spec.needs_tables and tables is None:
                    tables = mechanical_tables(root, plan, data, sorted({h for e in plan["evaluations"]
                                                                        if FM.METRICS[e["metric"]].needs_tables
                                                                        for h in e["params"]["horizons"]}))
                with torch.no_grad(), _sdpa(rt.get("sdpa")):
                    if spec.scope(ev["params"]) == "plan":
                        ctxs = [make_ctx(ev, g["sha1"], b, u["seed"], mdl, tables) for g in plan["games"]
                                for b in range(-(-plan["anchor_sets"][ev["anchor_set"]]["m"]
                                                 // plan["anchor_sets"][ev["anchor_set"]]["block"]))]
                        rows = spec.plan_fn(ctxs)
                    else:
                        ctx = make_ctx(ev, u["sha1"], u["block"], u["seed"], mdl, tables)
                        rows = spec.fn(ctx)
                        rows["gi"] = np.full(len(rows["f"]), ctx.gi, np.int32)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                validate_rows(rows)
                break
            except (FocalNaN, torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if isinstance(exc, FC.PlanMismatch):
                    raise
                attempt += 1
                _ledger(root, event="unit_error", unit=u["unit_id"], attempt=attempt, error=repr(exc)[:500])
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
                if attempt > retries:
                    failed.add(ev["id"])
                    rows = None
                    break
        if rows is None:
            status = EXIT_FAILED
            continue
        seconds = time.perf_counter() - u_t0
        blob = FC.npz_bytes(rows)
        npz, js = unit_paths(root, u["unit_id"])
        FC.atomic_write_bytes(npz, blob)
        done_now += 1
        if crash_after and done_now >= crash_after:
            os._exit(9)          # simulación de corte duro: npz escrito, json no
        meta = dict(schema=FC.UNIT_SCHEMA, unit_id=u["unit_id"], plan_sha256=plan_sha256, eval_id=ev["id"],
                    sha1=u["sha1"], block=u["block"], seed=u["seed"], npz_sha256=FC.sha256_bytes(blob),
                    n_rows=int(len(rows["f"])), columns=sorted(rows), seconds=seconds, attempts=attempt + 1,
                    device=device, torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
                    tables=(tables or {}).get("_sha") if spec.needs_tables else None, finished_utc=_utc())
        FC.atomic_write_json(js, meta)
        _ledger(root, event="unit_done", unit=u["unit_id"], seconds=seconds)
        if unit_deadline_s is not None and seconds > unit_deadline_s:
            _ledger(root, event="unit_deadline", unit=u["unit_id"], seconds=seconds)
            status = EXIT_PARTIAL
            break
    if status == EXIT_OK and not all(inventory(root, plan, plan_sha256, clean=False).values()):
        status = EXIT_PARTIAL
    # Informativo: si alguien edita el código en disco durante la sesión, el proceso sigue con lo ya importado
    # (lo verificado al arrancar); aquí queda constancia de la deriva en disco al cerrar.
    _ledger(root, event="session_end", status=status, seconds=time.perf_counter() - t0,
            code_drift_on_disk=FC.code_drift(plan["code"]))
    return status


def timing_summary(root: str, plan_sha256: str) -> dict:
    """Segundos por evaluación sumando las unidades terminadas (no entra en aggregate/: no es determinista)."""
    plan = read_plan(root, plan_sha256, check_code=False)
    per = {}
    for u in plan["units"]:
        _, js = unit_paths(root, u["unit_id"])
        if os.path.exists(js):
            with open(js, encoding="utf-8") as fh:
                meta = json.load(fh)
            d = per.setdefault(u["eval_id"], dict(seconds=0.0, units=0, device=meta["device"]))
            d["seconds"] += meta["seconds"]
            d["units"] += 1
    return per


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan-sha256", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--deadline-seconds", type=float, default=None)
    ap.add_argument("--unit-deadline-seconds", type=float, default=None)
    ap.add_argument("--max-units", type=int, default=None, help="para pruebas: corta tras N unidades nuevas")
    ap.add_argument("--retries", type=int, default=1)
    a = ap.parse_args(argv)
    code = run(a.root, a.plan_sha256, a.device, a.deadline_seconds, a.unit_deadline_seconds, a.max_units,
               a.retries)
    print(json.dumps(dict(status=code, timing=timing_summary(a.root, a.plan_sha256)), ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
