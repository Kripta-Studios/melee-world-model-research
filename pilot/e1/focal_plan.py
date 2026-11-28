"""Plan sellado del evaluador focal de E1 (T-11; ruta_sota/07 §3.2).

El plan es un JSON canónico inmutable (``plan.json``) más ``anchors.npz`` (determinista byte a byte). Fija:
caché (SHA-256 de ``index.json`` y ``vocab.json``), partidas (solo val, con su mitad V_a/V_b), conjuntos de anclas
(regla por hash, m, h_max, bloque), checkpoints (SHA-256 de ``ckpt.pt`` y ``config.json``), evaluaciones
(métrica registrada + versión, papeles -> checkpoint, parámetros), la lista de unidades con su semilla, el
dispositivo y el batch, la configuración de la agregación y la huella del código. El SHA-256 de ``plan.json`` es
el sello: ``focal_eval.py`` y ``focal_aggregate.py`` lo exigen como argumento.

Uso:
  python -X utf8 pilot/e1/focal_plan.py --spec spec.json --out D:/melee-data/e1_runs_dev/focal_x
  python -X utf8 pilot/e1/focal_plan.py --preset legacy_exploratory --out D:/melee-data/e1_runs_dev/focal_repro
  python -X utf8 pilot/e1/focal_plan.py --preset val_base --out D:/melee-data/e1_runs_dev/focal_val
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import e1common as E  # noqa: E402
import focal_common as FC  # noqa: E402
import focal_metrics as FM  # noqa: E402

DEFAULT_CACHE = os.path.join(E.DATA, "cache", "e1_v1_trval")
DEFAULT_ARTIFACTS = os.path.join(E.DATA, "runpod_cal_checkpoint")
DEFAULT_PROJECTILES = os.path.join(E.DATA, "cache", "e1_v1_trval_items", "projectiles.npy")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,47}$")
# Brazo esperado del checkpoint por (métrica, papel). Una métrica nueva sin entrada no se comprueba aquí.
ARMS = {("q_ctrl", "model"): "q", ("w0s_ar", "model"): "w0s", ("w0s_present_q", "model"): "w0s",
        ("w0s_present_q", "q"): "q", ("w1l", "model"): "w1l", ("w0s_direct", "model"): "w0s_direct"}
ARMS.update({("q_act_rc", "model"): "q", ("q_seq_chain", "model"): "q",
             ("direct_qseqK", "model"): "w0s_direct", ("direct_qseqK", "q"): "q"})


def _read_cache_index(cache: str) -> tuple[dict, str, str]:
    FC.guard_path(cache)
    with open(os.path.join(cache, "index.json"), "rb") as fh:
        raw = fh.read()
    idx = json.loads(raw.decode("utf-8"))
    if idx.get("split_key") != E.SPLIT_KEY:
        raise E.TestSplitAccess(f"caché con split {idx.get('split_key')} (se espera {E.SPLIT_KEY})")
    if idx.get("contains_test") or not set(idx.get("splits", [])) <= set(E.ALLOWED):
        raise E.TestSplitAccess("la caché declara contener test: el evaluador focal solo admite train/val")
    FC.guard_games(idx["games"])
    return idx, FC.sha256_bytes(raw), FC.sha256_file(os.path.join(cache, "vocab.json"))


def _projectiles_entry(path: str | None, idx: dict) -> dict | None:
    if not path:
        return None
    FC.guard_path(path)
    side_index = os.path.join(os.path.dirname(os.path.abspath(path)), "index.json")
    with open(side_index, "rb") as fh:
        raw = fh.read()
    side = json.loads(raw.decode("utf-8"))
    ident = lambda rows: [(g["sha1"], g["split"], int(g["start"]), int(g["n"])) for g in rows]  # noqa: E731
    if ident(side.get("games", [])) != ident(idx["games"]):
        raise ValueError("el índice del sidecar de proyectiles no coincide con la caché base")
    return dict(path=os.path.abspath(path), index_sha256=FC.sha256_bytes(raw), bytes=os.path.getsize(path))


def _checkpoint_entry(run_dir: str, game_sha1s: list[str]) -> dict:
    FC.guard_path(run_dir)
    ckpt, cfg_path = os.path.join(run_dir, "ckpt.pt"), os.path.join(run_dir, "config.json")
    with open(cfg_path, "rb") as fh:
        cfg_raw = fh.read()
    cfg = json.loads(cfg_raw.decode("utf-8"))
    if cfg.get("test_games") or cfg.get("contains_test") is True:
        raise E.TestSplitAccess(f"{run_dir}: la configuración del checkpoint contiene test")
    train, val = cfg.get("train_games"), cfg.get("val_games")
    if not train or not val:
        raise ValueError(f"{run_dir}: faltan train_games/val_games; no se puede probar que no hay fuga")
    train, val = set(train), set(val)
    leaked = [s for s in game_sha1s if s in train]
    if leaked:
        raise ValueError(f"{run_dir}: {len(leaked)} partidas del plan están en el train del checkpoint")
    missing = [s for s in game_sha1s if s not in val]
    if missing:
        raise ValueError(f"{run_dir}: {len(missing)} partidas del plan no están en el val del checkpoint")
    return dict(path=os.path.abspath(ckpt), sha256=FC.sha256_file(ckpt), bytes=os.path.getsize(ckpt),
                config_path=os.path.abspath(cfg_path), config_sha256=FC.sha256_bytes(cfg_raw),
                arm=cfg.get("arm"), enc_kind=cfg.get("enc_kind"), seed=cfg.get("seed"))


def enumerate_units(plan: dict) -> list[dict]:
    """Unidades atómicas (evaluación, partida, bloque de anclas) en orden lexicográfico de ``unit_id``."""
    units = []
    for ev in plan["evaluations"]:
        spec = FM.METRICS[ev["metric"]]
        aset = plan["anchor_sets"][ev["anchor_set"]]
        shas = [plan["checkpoints"][ev["roles"][r]]["sha256"] for r in sorted(ev["roles"])]
        tag = ev["id"] + ("__" + FC.sha256_text("+".join(shas))[:12] if shas else "")
        if spec.scope(ev["params"]) == "plan":
            units.append(dict(unit_id=f"{tag}/ALL_b000", eval_id=ev["id"], sha1="ALL", block=0,
                              seed=FC.unit_seed(plan["seed"], shas, "ALL", ev["id"], 0)))
            continue
        n_blocks = -(-int(aset["m"]) // int(aset["block"]))
        for g in plan["games"]:
            for b in range(n_blocks):
                units.append(dict(unit_id=f"{tag}/{g['sha1'][:10]}_b{b:03d}", eval_id=ev["id"], sha1=g["sha1"],
                                  block=b, seed=FC.unit_seed(plan["seed"], shas, g["sha1"], ev["id"], b)))
    units.sort(key=lambda u: u["unit_id"])
    ids = [u["unit_id"] for u in units]
    if len(set(ids)) != len(ids):
        raise ValueError("unit_id duplicados (prefijos sha1[:10] coincidentes)")
    return units


def build_plan(spec: dict) -> tuple[dict, dict]:
    """spec -> (plan, anclas). No escribe nada. Falla ante cualquier partida o ruta de test."""
    cache = os.path.abspath(spec.get("cache", DEFAULT_CACHE))
    idx, index_sha, vocab_sha = _read_cache_index(cache)
    by_sha = {g["sha1"]: g for g in idx["games"]}
    sel = spec["games"]
    if sel == "val":
        sha1s = sorted(g["sha1"] for g in idx["games"] if g["split"] == "val")
    else:
        sha1s = list(sel)
    if len(set(sha1s)) != len(sha1s):
        raise ValueError("partidas repetidas en el plan")
    unknown = [s for s in sha1s if s not in by_sha]
    if unknown:
        raise ValueError(f"{len(unknown)} partidas no están en la caché: {unknown[:3]}")
    games = [by_sha[s] for s in sha1s]
    FC.guard_games(games, require_split="val")
    plan_games = [dict(sha1=g["sha1"], n=int(g["n"]), stage=int(g["stage"]), start=int(g["start"]),
                       split=g["split"], bucket=FC.bucket(g["sha1"]), half=FC.val_half(g["sha1"])) for g in games]
    n_a = sum(g["half"] == "A" for g in plan_games)
    all_val = sorted(sha1s) == sorted(g["sha1"] for g in idx["games"] if g["split"] == "val")
    if all_val and index_sha == FC.CANONICAL_INDEX_SHA256 and (n_a, len(games) - n_a) != FC.VAB_EXPECTED:
        raise ValueError(f"V_a/V_b = {n_a}/{len(games) - n_a}, se esperaba {FC.VAB_EXPECTED}")

    anchor_sets, anchors = {}, {}
    for name, a in sorted(spec["anchor_sets"].items()):
        if not ID_RE.match(name):
            raise ValueError(f"nombre de conjunto de anclas inválido: {name}")
        a = dict(salt=a.get("salt", FC.DEFAULT_ANCHOR_SALT), hist=int(a.get("hist", FC.ANCHOR_HIST)),
                 h_max=int(a.get("h_max", 19)), m=int(a["m"]), block=int(a.get("block", a["m"])))
        anchor_sets[name] = a
        for g in plan_games:
            anchors[f"{name}/{g['sha1']}"] = FC.select_anchors(g["sha1"], g["n"], a["m"], a["salt"], a["hist"],
                                                               a["h_max"])

    roles_used = {cid for ev in spec["evaluations"] for cid in ev.get("roles", {}).values()}
    checkpoints = {}
    for cid, run_dir in sorted(spec.get("checkpoints", {}).items()):
        if cid in roles_used:
            checkpoints[cid] = _checkpoint_entry(run_dir, sha1s)

    evaluations = []
    for ev in spec["evaluations"]:
        if not ID_RE.match(ev["id"]):
            raise ValueError(f"id de evaluación inválido: {ev['id']}")
        if ev["metric"] not in FM.METRICS:
            raise ValueError(f"métrica no registrada: {ev['metric']}")
        mspec = FM.METRICS[ev["metric"]]
        roles = dict(ev.get("roles", {}))
        if tuple(sorted(roles)) != tuple(sorted(mspec.roles)):
            raise ValueError(f"{ev['id']}: papeles {sorted(roles)} != {sorted(mspec.roles)}")
        for role, cid in roles.items():
            want = ARMS.get((ev["metric"], role))
            if want and checkpoints[cid]["arm"] != want:
                raise ValueError(f"{ev['id']}: {cid} es '{checkpoints[cid]['arm']}', se espera '{want}'")
        aset = anchor_sets[ev["anchor_set"]]
        params = dict(ev.get("params", {}))
        if int(mspec.lookahead(params)) > aset["h_max"]:
            raise ValueError(f"{ev['id']}: lee hasta f+{mspec.lookahead(params)} > h_max={aset['h_max']}")
        evaluations.append(dict(id=ev["id"], metric=ev["metric"], metric_version=mspec.version, roles=roles,
                                anchor_set=ev["anchor_set"], params=params,
                                batch=int(ev.get("batch", spec.get("runtime", {}).get("batch", 512))),
                                labels=dict(ev.get("labels", {}))))
    if len({e["id"] for e in evaluations}) != len(evaluations):
        raise ValueError("ids de evaluación repetidos")

    runtime = dict(device=spec.get("runtime", {}).get("device", "cpu"),
                   threads=int(spec.get("runtime", {}).get("threads", 2)),
                   sdpa=spec.get("runtime", {}).get("sdpa", "math"))
    agg = dict(weighting="game_equal", rc_weighting="pooled", bootstrap_reps=FC.BOOT_REPS,
               bootstrap_seed=FC.PROJECT_SEED, thresholds=list(FC.TAU_GRID), comparisons=[],
               legacy_paired=False, exploratory_games=_exploratory_games())
    agg.update(spec.get("aggregate", {}))
    ev_by_id = {e["id"]: e for e in evaluations}
    for a in agg.get("q_route", []):
        if a.get("model") not in ev_by_id or a.get("table") not in ev_by_id:
            raise ValueError(f"análisis q_route {a.get('id')}: evaluación model/table desconocida")
        me, te = ev_by_id[a["model"]], ev_by_id[a["table"]]
        if me["anchor_set"] != te["anchor_set"]:
            raise ValueError(f"análisis q_route {a.get('id')}: model y table deben usar las mismas anclas")
    anchors_blob = FC.npz_bytes(anchors)
    plan = dict(schema=FC.PLAN_SCHEMA, name=spec.get("name", "focal"), seed=int(spec.get("seed", FC.PROJECT_SEED)),
                cache=dict(path=cache, index_sha256=index_sha, vocab_sha256=vocab_sha,
                           projectiles=_projectiles_entry(spec.get("projectiles"), idx)),
                games=plan_games, anchor_sets=anchor_sets, anchors_sha256=FC.sha256_bytes(anchors_blob),
                checkpoints=checkpoints, evaluations=evaluations, runtime=runtime, aggregate=agg,
                code=FC.code_fingerprint(), contains_test=False, splits=["val"])
    plan["units"] = enumerate_units(plan)
    return plan, anchors


def _exploratory_games() -> list[str]:
    import cal_checkpoint_eval as CE   # solo la constante: la lista sellada del protocolo exploratorio
    return list(CE.SELECTED_SHA1)


def write_plan(out: str, plan: dict, anchors: dict) -> str:
    """Escribe plan.json y anchors.npz de forma atómica. Un plan existente distinto no se sobrescribe."""
    FC.guard_path(out)
    data, blob = FC.canonical_json(plan), FC.npz_bytes(anchors)
    if FC.sha256_bytes(blob) != plan["anchors_sha256"]:
        raise RuntimeError("anchors.npz no es determinista")
    path = os.path.join(out, "plan.json")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            if fh.read() != data:
                raise FC.PlanMismatch(f"{path} ya existe con otro contenido: el plan es inmutable")
    FC.atomic_write_bytes(os.path.join(out, "anchors.npz"), blob)
    FC.atomic_write_bytes(path, data)
    sha = FC.sha256_bytes(data)
    FC.atomic_write_bytes(os.path.join(out, "plan.sha256"), (sha + "  plan.json\n").encode())
    return sha


# ---------------------------------------------------------------- presets
def preset_legacy_exploratory(artifacts=DEFAULT_ARTIFACTS, cache=DEFAULT_CACHE, projectiles=DEFAULT_PROJECTILES,
                              device="cuda") -> dict:
    """Mismos checkpoints, partidas, anclas (sal heredada, h <= 13), métricas, batch y RNG que el exploratorio
    (evidence/E1/reduced_predictability/cal_checkpoint_exploratory). Solo sirve para la prueba de aceptación (c)."""
    import cal_checkpoint_eval as CE
    ck = {}
    for fam, short in (("q", "q"), ("w0s_ar", "w0"), ("w1l", "w1")):
        for arch, a in (("prereg_base", "base"), ("prereg16_items", "items")):
            ck[f"{short}_{a}"] = os.path.join(artifacts, f"profile_4090_{fam}_{arch}_s0")
    evs = []
    for arch, a in (("prereg_base", "base"), ("prereg16_items", "items")):
        lab = lambda fam, var: dict(run=f"profile_4090_{fam}_{arch}_s0", architecture=arch,  # noqa: E731
                                    family=fam, variant=var)
        evs += [dict(id=f"q_{a}", metric="q_ctrl", roles=dict(model=f"q_{a}"), anchor_set="legacy",
                     params=dict(horizons=[7, 13]), labels=lab("q", "I_full")),
                dict(id=f"w0_{a}", metric="w0s_ar", roles=dict(model=f"w0_{a}"), anchor_set="legacy",
                     params=dict(horizons=[4, 8], variant="oracle_u"), labels=lab("w0s_ar", "oracle_u")),
                dict(id=f"w1_{a}", metric="w1l", roles=dict(model=f"w1_{a}"), anchor_set="legacy",
                     params=dict(horizons=[4, 8]), labels=lab("w1l", "oracle_u")),
                dict(id=f"pq_{a}", metric="w0s_present_q", roles=dict(model=f"w0_{a}", q=f"q_{a}"),
                     anchor_set="legacy", batch=64,
                     params=dict(horizons=[4, 8], K=8, rng_mode="legacy_stream", rng_seed=FC.PROJECT_SEED),
                     labels=dict(lab("w0s_ar", "present_q_mix"), run=f"profile_4090_w0s_ar_{arch}_s0"))]
    return dict(name="legacy_exploratory_repro", cache=cache, projectiles=projectiles, games=list(CE.SELECTED_SHA1),
                anchor_sets=dict(legacy=dict(salt=FC.LEGACY_ANCHOR_SALT, hist=16, h_max=13, m=256, block=256)),
                checkpoints=ck, evaluations=evs, runtime=dict(device=device, threads=2, sdpa="auto", batch=512),
                aggregate=dict(legacy_paired=True))


def preset_val_base(artifacts=DEFAULT_ARTIFACTS, cache=DEFAULT_CACHE, device="cuda") -> dict:
    """Plan de la fase 1 sobre las 333 partidas de val con los checkpoints base existentes: q-ctrl a h ∈ {1,7,13,19}
    y W1-L base (m=256), y la tabla mecánica a h ∈ {7,13,19} (m=1.024). Mide el coste por checkpoint (07 §3.4)."""
    return dict(name="val_base_phase1_shape", cache=cache, games="val",
                anchor_sets=dict(m256=dict(m=256, block=256, h_max=19), m1024=dict(m=1024, block=256, h_max=19)),
                checkpoints=dict(q_base=os.path.join(artifacts, "profile_4090_q_prereg_base_s0"),
                                 w1_base=os.path.join(artifacts, "profile_4090_w1l_prereg_base_s0")),
                evaluations=[dict(id="q_base", metric="q_ctrl", roles=dict(model="q_base"), anchor_set="m256",
                                  params=dict(horizons=[1, 7, 13, 19])),
                             dict(id="q_base_ihuman", metric="q_ctrl", roles=dict(model="q_base"),
                                  anchor_set="m256", params=dict(horizons=[1, 7, 13, 19], regime="I_human")),
                             dict(id="w1_base", metric="w1l", roles=dict(model="w1_base"), anchor_set="m256",
                                  params=dict(horizons=[4, 8, 12, 16])),
                             dict(id="table", metric="table_rc", roles={}, anchor_set="m1024",
                                  params=dict(horizons=[7, 13, 19]))],
                runtime=dict(device=device, threads=2, sdpa="math", batch=512))


PRESETS = dict(legacy_exploratory=preset_legacy_exploratory, val_base=preset_val_base)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--spec", help="JSON con la especificación del plan")
    g.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--out", required=True, help="directorio del plan (fuera de evidence/)")
    ap.add_argument("--device", default=None, help="sobrescribe runtime.device del preset")
    a = ap.parse_args(argv)
    if os.path.abspath(a.out).replace("\\", "/").startswith(os.path.join(E.REPO, "evidence").replace("\\", "/")):
        raise SystemExit("las salidas del evaluador focal no van a evidence/")
    if a.spec:
        with open(a.spec, encoding="utf-8") as fh:
            spec = json.load(fh)
    else:
        spec = PRESETS[a.preset]()
    if a.device:
        spec.setdefault("runtime", {})["device"] = a.device
    plan, anchors = build_plan(spec)
    sha = write_plan(a.out, plan, anchors)
    n_a = sum(g["half"] == "A" for g in plan["games"])
    print(json.dumps(dict(plan_sha256=sha, out=os.path.abspath(a.out), games=len(plan["games"]), V_a=n_a,
                          V_b=len(plan["games"]) - n_a, units=len(plan["units"]),
                          evaluations=[e["id"] for e in plan["evaluations"]]), ensure_ascii=False))
    return sha


if __name__ == "__main__":
    main()
