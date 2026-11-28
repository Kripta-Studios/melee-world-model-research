"""T-12 · Prueba de paridad del adaptador y error de las políticas de ítems (solo train y val).

Para cada partida seleccionada de la caché `e1_v1_trval_items` (la guarda `e1common.assert_split_allowed`
recalcula el split con el hash del sha1 y rechaza cualquier partida que no sea train o val):

1. frame -> caché: `adapter_faynt.a6_frame_to_row` sobre el NPZ A6 frente a la caché en disco (columna a columna) y
   `build_cache.extract_projectiles` frente a `projectiles.npy`.
2. ida y vuelta frame -> caché -> Game de Faynt frente a frame -> Game directo (semántica de `parse_peppi.py`),
   hoja a hoja, en las dos perspectivas (p0 = puerto bajo y p0 = puerto alto).
3. Ítems: I0, I1 e I1 sin caducidad frente a los ítems reales en F + D, D ∈ {6, 12, 18}, por identidad
   (spawn_id) y por ranura de Faynt.

No lee splits.jsonl (que lista también el test retirado) ni la reserva independiente. Escribe solo agregados (ningún
sha1 ni identificador de jugador) en `--out` (por defecto fuera del repositorio, bajo $E0_DATA/adapter_parity).

Uso:
  E0_DATA=D:/melee-data python -X utf8 pilot/e1/adapter_parity.py --n-train 30 --n-val 30
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import json
import os
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import adapter_faynt as AD  # noqa: E402
import build_cache as BC  # noqa: E402
import e1common as E  # noqa: E402

import common as C  # noqa: E402  (pilot/e0/models/common.py)

D_LIST = (6, 12, 18)
POLICIES = ("I_vacio", "I0", "I1", "I1_sin_caducidad")
FLOAT_TOL = 1e-6
A6_KEYS = sorted(set(C.CONT) | {"action", "facing", "airborne", "jumps_left", "stocks", "hurtbox", "buttons_phys",
                                "joy_x", "joy_y", "cstick_x", "cstick_y", "trig_l_phys", "trig_r_phys", "flags4",
                                "buttons", "trigger", "character"})


def select_games(cache: str, n_train: int, n_val: int, seed: int) -> list:
    with open(os.path.join(cache, "index.json"), encoding="utf-8") as fh:
        idx = json.load(fh)
    games = idx["games"]
    E.assert_split_allowed(games, allow_test=False, context="adapter_parity")   # recalcula el split por hash
    for g in games:
        if "independent" in str(g.get("source_dir", "")).lower():
            raise E.TestSplitAccess("la reserva independiente no se abre en la paridad")
    rng = np.random.default_rng(seed)
    out = []
    for sp, n in (("train", n_train), ("val", n_val)):
        gs = [g for g in games if g["split"] == sp]
        # n = 0 -> ninguna; n < 0 -> todas las del split
        pick = np.arange(len(gs)) if n < 0 else rng.choice(len(gs), size=min(n, len(gs)), replace=False)
        out += [gs[i] for i in sorted(pick)]
    E.assert_split_allowed(out, allow_test=False, context="adapter_parity")
    return out


class FieldAcc:
    def __init__(self):
        self.d = defaultdict(lambda: [0, 0, 0.0])   # n, mismatches, max |err|

    def add_batch(self, keys: list, is_float: list, A: list, Bv: list):
        """A, Bv: listas de `leaf_values` (un frame por elemento) en el orden de `keys`. NaN == NaN."""
        if not A:
            return
        a, b = np.asarray(A, np.float64), np.asarray(Bv, np.float64)
        both_nan = np.isnan(a) & np.isnan(b)
        err = np.where(both_nan, 0.0, np.abs(a - b))
        err = np.where(np.isnan(err), np.inf, err)
        tol = np.where(np.asarray(is_float), FLOAT_TOL, 0.0)
        bad = err > tol[None, :]
        for j, k in enumerate(keys):
            acc = self.d[k]
            acc[0] += len(a)
            acc[1] += int(bad[:, j].sum())
            acc[2] = max(acc[2], float(err[:, j].max()))

    def table(self) -> dict:
        return {k: dict(n=v[0], mismatch=v[1], rate=v[1] / max(v[0], 1), max_abs_err=v[2]) for k, v in self.d.items()}


def item_metrics_init():
    return dict(anchors=0, anchors_with_items=0, n_real=0, n_pred=0, matched=0, missed_new=0, missed_dropped=0,
                false_pos=0, slots=0, slot_exists_agree=0, slot_both=0, slot_type_state_agree=0, err=[], slot_err=[],
                by_cat={})


def item_cat(it) -> str:
    """Categoría para el desglose: láser de Fox (tipo 54), otros ítems de los jugadores, ítems sin dueño."""
    if it.owner < 0:
        return "sin_dueno"
    return "laser_fox_54" if it.type == 54 else "otros_con_dueno"


def _cat(acc, it):
    return acc["by_cat"].setdefault(item_cat(it), dict(n_real=0, matched=0, missed_new=0, false_pos=0, err=[]))


def compare_items(pred: list, real: list, items_F: list, pred_items, real_items, acc: dict):
    """pred/real: [ItemObs] con spawn_id; pred_items/real_items: Items de Faynt (15 ranuras)."""
    acc["anchors"] += 1
    if not real and not pred and not items_F:
        return
    acc["anchors_with_items"] += 1
    P = {it.spawn_id: it for it in pred}
    R = {it.spawn_id: it for it in real}
    F = {it.spawn_id for it in items_F}
    acc["n_real"] += len(R)
    acc["n_pred"] += len(P)
    for sid, r in R.items():
        c = _cat(acc, r)
        c["n_real"] += 1
        if sid in P:
            e = float(np.hypot(P[sid].x - r.x, P[sid].y - r.y))
            acc["matched"] += 1
            acc["err"].append(e)
            c["matched"] += 1
            c["err"].append(e)
        elif sid in F:
            acc["missed_dropped"] += 1
        else:
            acc["missed_new"] += 1
            c["missed_new"] += 1
    for sid, p in P.items():
        if sid not in R:
            acc["false_pos"] += 1
            _cat(acc, p)["false_pos"] += 1
    for a, b in zip(pred_items, real_items):
        acc["slots"] += 1
        acc["slot_exists_agree"] += int(bool(a.exists) == bool(b.exists))
        if a.exists and b.exists:
            acc["slot_both"] += 1
            acc["slot_type_state_agree"] += int(a.type == b.type and a.state == b.state)
            acc["slot_err"].append(float(np.hypot(float(a.x) - float(b.x), float(a.y) - float(b.y))))


def finish_items(acc: dict) -> dict:
    out = {k: v for k, v in acc.items() if k not in ("err", "slot_err", "by_cat")}
    out["by_cat"] = {}
    for name, c in sorted(acc["by_cat"].items()):
        e = np.asarray(c["err"], np.float64)
        d = {k: v for k, v in c.items() if k != "err"}
        d["recall"] = c["matched"] / max(c["n_real"], 1)
        if len(e):
            d.update(err_mean=float(e.mean()), err_p50=float(np.percentile(e, 50)),
                     err_p90=float(np.percentile(e, 90)), err_p99=float(np.percentile(e, 99)))
        out["by_cat"][name] = d
    for key in ("err", "slot_err"):
        e = np.asarray(acc[key], np.float64)
        out[key + "_n"] = int(len(e))
        if len(e):
            out[key + "_mean"] = float(e.mean())
            for q in (50, 90, 99):
                out[f"{key}_p{q}"] = float(np.percentile(e, q))
    nr = max(out["n_real"], 1)
    out["recall"] = out["matched"] / nr
    out["precision"] = out["matched"] / max(out["n_pred"], 1)
    out["frac_real_new_in_window"] = out["missed_new"] / nr
    out["slot_exists_agree_rate"] = out["slot_exists_agree"] / max(out["slots"], 1)
    return out


def run_game(g: dict, arrs: dict, proj_mm, stride: int, anchor_stride: int, fields: FieldAcc,
             fields_flip: FieldAcc, items_acc: dict, checks: dict):
    path = os.path.join(g["source_dir"], g["sha1"] + ".npz")
    with np.load(path) as zf:
        z = {k: zf[k] for k in zf.files}
    if json.loads(str(z["meta_json"]))["sha1"] != g["sha1"]:
        raise E.TestSplitAccess("NPZ con identidad incoherente")
    keep = z["frame_id"] >= 0
    rows_idx = np.flatnonzero(keep)
    n = len(rows_idx)
    s0 = g["start"]
    if n != g["n"]:
        raise ValueError("longitud incoherente con la caché")
    # 1. frame -> caché
    a6 = {k: z[k][keep] for k in A6_KEYS}
    R_a6 = AD.a6_frame_to_row(a6)
    R_cache = E.raw_rows({f: np.asarray(arrs[f][s0:s0 + n]) for f in C.ALL_FIELDS})
    eqcol = (R_a6 == R_cache).all(axis=(0, 1))
    checks["frames"] += n
    checks["row_columns_equal_all"] &= bool(eqcol.all())
    checks["row_mismatch_cells"] += int((R_a6 != R_cache).sum())
    proj_ref, _ = BC.extract_projectiles(z)
    proj_disk = np.asarray(proj_mm[s0:s0 + n])
    checks["projectiles_equal"] &= bool(np.array_equal(proj_ref, proj_disk))
    fid = z["frame_id"][keep]
    checks["frame_id_is_local_index"] += int((fid == np.arange(n)).sum())
    chars = z["character"][keep]
    const = bool((chars == chars[0]).all())
    checks["character_constant_games"] += int(const)
    checks["games"] += 1
    stage = int(g["stage"])
    checks["stages"][str(stage)] = checks["stages"].get(str(stage), 0) + 1

    # 2. Faynt, dos perspectivas. Ítems directos con el asignador del Parser sobre TODAS las filas (también la
    #    cuenta atrás, como vería el Parser en vivo); los de la caché, con identidades reconstruidas.
    for persp, acc in (((0, 1), fields), ((1, 0), fields_flip)):
        a6_items = AD.a6_items_by_row(z, persp)
        asg = AD.ItemAssigner()
        direct_items, snaps, where = {}, {}, {}
        anchors = set(range(1, n - max(D_LIST), anchor_stride)) if persp == (0, 1) else set()
        for r_all in range(len(z["frame_id"])):
            its, wh = AD.items_to_faynt(a6_items[r_all], asg)
            if keep[r_all]:
                i = r_all - rows_idx[0]
                direct_items[i], where[i] = its, wh
                if i in anchors:
                    snaps[i] = asg.clone()
        tracker, asg_c = AD.CacheItemTracker(flip_owner=persp == (1, 0)), AD.ItemAssigner()
        R_p = R_cache[:, list(persp)]
        ch = (int(chars[0, persp[0]]), int(chars[0, persp[1]]))
        VA, VB, keys = [], [], None
        for i in range(n):
            cache_its, _ = AD.items_to_faynt(tracker.step(proj_disk[i]), asg_c)
            if i % stride:
                continue
            fr = {k: a6[k][i] for k in A6_KEYS}
            fr["frame_id"] = fid[i]
            gd = AD.a6_frame_to_game(fr, stage_external=stage, items=direct_items[i], perspective=persp)
            gc = AD.game_from_row(R_p[i], characters=ch, stage_external=stage, frame_id=i, items=cache_its)
            if keys is None:
                flat = AD.flatten(gd)
                keys = list(flat)
                is_float = [isinstance(v, (np.floating, float)) for v in flat.values()]
            VA.append(AD.leaf_values(gc))
            VB.append(AD.leaf_values(gd))
        acc.add_batch(keys, is_float, VA, VB)
        # 3. Ítems: I0 / I1 desde los ítems REALES de s_{F-1}, s_F (lo que el arnés tiene del Parser de s_F)
        if persp != (0, 1):
            continue
        for F in sorted(anchors):
            rF, rP = rows_idx[F], rows_idx[F - 1]
            for D in D_LIST:
                real = a6_items[rows_idx[F + D]]
                for pol in POLICIES:
                    pred = [] if pol == "I_vacio" else AD.ITEM_POLICIES[pol](a6_items[rP], a6_items[rF], D)
                    p_items, _ = AD.items_to_faynt(pred, snaps[F].clone())
                    compare_items(pred, real, a6_items[rF], p_items, direct_items[F + D], items_acc[(D, pol)])


def summarize_fields(t: dict) -> dict:
    """Agrupa hojas: p*.controller.*, items.*, resto por campo (p0 y p1 juntos)."""
    groups = defaultdict(lambda: [0, 0, 0.0])
    for k, v in t.items():
        parts = k.split(".")
        if parts[0] in ("p0", "p1"):
            key = ".".join(parts[1:3]) if parts[1] == "controller" else ".".join(parts[1:])
            key = f"player.{key}"
        elif parts[0] == "items":
            key = f"items.{parts[-1]}"
        else:
            key = k
        gacc = groups[key]
        gacc[0] += v["n"]
        gacc[1] += v["mismatch"]
        gacc[2] = max(gacc[2], v["max_abs_err"])
    return {k: dict(n=v[0], mismatch=v[1], rate=v[1] / max(v[0], 1), max_abs_err=v[2]) for k, v in sorted(groups.items())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(E.CACHE_ROOT, "e1_v1_trval_items"))
    ap.add_argument("--n-train", type=int, default=30)
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1, help="frames entre comparaciones de Game (los ítems, todos)")
    ap.add_argument("--anchor-stride", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(E.DATA, "adapter_parity"))
    a = ap.parse_args(argv)
    t0 = time.time()
    games = select_games(a.cache, a.n_train, a.n_val, a.seed)
    arrs = {f: np.load(os.path.join(a.cache, f + ".npy"), mmap_mode="r") for f in C.ALL_FIELDS}
    proj_mm = np.load(os.path.join(a.cache, "projectiles.npy"), mmap_mode="r")
    result = dict(meta=dict(cache=os.path.basename(a.cache), seed=a.seed, stride=a.stride,
                            anchor_stride=a.anchor_stride, d_list=list(D_LIST), policies=list(POLICIES),
                            n_games={sp: sum(g["split"] == sp for g in games) for sp in ("train", "val")},
                            utc=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                            note="solo agregados; sin sha1 ni identificadores"))
    for sp in ("train", "val"):
        fields, fields_flip = FieldAcc(), FieldAcc()
        items_acc = {(D, p): item_metrics_init() for D in D_LIST for p in POLICIES}
        checks = dict(games=0, frames=0, row_columns_equal_all=True, row_mismatch_cells=0, projectiles_equal=True,
                      frame_id_is_local_index=0, character_constant_games=0, stages={})
        for k, g in enumerate([g for g in games if g["split"] == sp]):
            run_game(g, arrs, proj_mm, a.stride, a.anchor_stride, fields, fields_flip, items_acc, checks)
            print(f"[{time.time() - t0:6.0f}s] {sp} {k + 1}", flush=True)
        result[sp] = dict(checks=checks, fields_p0_low_port=summarize_fields(fields.table()),
                          fields_p0_high_port=summarize_fields(fields_flip.table()),
                          leaves_p0_low_port=fields.table(),
                          items={f"D={D}|{p}": finish_items(items_acc[(D, p)]) for D in D_LIST for p in POLICIES})
    result["meta"]["seconds"] = round(time.time() - t0, 1)
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, f"parity_{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    E.dump_json(dst, result)
    print_summary(result)
    print("salida:", dst)
    return result


def print_summary(res: dict):
    for sp in ("train", "val"):
        if sp not in res:
            continue
        r = res[sp]
        print(f"== {sp}: {r['checks']}")
        for k, v in r["fields_p0_low_port"].items():
            v2 = r["fields_p0_high_port"].get(k, {})
            print(f"  {k:32s} tasa={v['rate']:.6f} max|err|={v['max_abs_err']:.3g}  (p0=alto: {v2.get('rate', float('nan')):.6f})")
        for k, v in r["items"].items():
            print(f"  {k:24s} recall={v['recall']:.3f} prec={v['precision']:.3f} nuevos={v['frac_real_new_in_window']:.3f} "
                  f"err_med={v.get('err_p50', float('nan')):.2f} err_p90={v.get('err_p90', float('nan')):.2f} "
                  f"ranura_exists={v['slot_exists_agree_rate']:.4f}")


if __name__ == "__main__":
    main()
