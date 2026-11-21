"""Evaluación FINAL de E1 en el test independiente sellado.

Condiciones (preregistro, uso_de_splits.test y criterios_de_parada):
- se exige --allow-test explícito;
- se exige `evidence/E1/frozen_models.sha256` con el sha256 de cada ckpt.pt que se evalúa, y deben coincidir
  (el test se abre UNA vez, después de congelar todos los checkpoints);
- se exige el plan independiente fijado, su sello reproducible y hashes SHA256 de toda la caché antes de abrir arrays;
- el test A6 anterior está retirado y no se acepta por ninguna ruta de este workflow.

Pasos: (1) caché con train+val+test (`--cache-out`), (2) suelos ajustados en train y medidos en test, (3) cada run
congelado se evalúa en test con el mismo código de evaluate.py; salidas en `<out>/<nombre del run>/`.

Uso:
  python -X utf8 pilot/e1/final_eval.py --allow-test --cache-out $E0_DATA/cache/e1_independent \
      --independent-test-seal evidence/E1/independent_test_seal.json \
      --final-run-plan evidence/E1/final_run_plan.json \
      --runs RUN1 RUN2 ... [--q-run RUN_Q] --out $E0_DATA/e1_final
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import e1common as E  # noqa: E402
import independent_test as IT  # noqa: E402
import build_cache as BC  # noqa: E402
import data as DT  # noqa: E402
import evaluate as EV  # noqa: E402
import floors_e1 as FE  # noqa: E402
import train as T  # noqa: E402

import floors as FL  # noqa: E402

FROZEN = E.FROZEN_MODELS


def check_frozen(runs):
    E.verify_frozen_checkpoints([T.ckpt_path(run) for run in runs], frozen_file=FROZEN)


def associate_q_runs(target_configs, q_configs):
    """run W0-S con present_q -> q-run del mismo seed; duplicados o ausencias abortan antes de test."""
    by_seed = {}
    for run, cfg in q_configs.items():
        if cfg.get("arm") != "q":
            raise ValueError(f"{run} no es un checkpoint q")
        seed = int(cfg["seed"])
        if seed in by_seed:
            raise ValueError(f"más de un q-run para seed {seed}: {by_seed[seed]}, {run}")
        by_seed[seed] = run
    out = {}
    needed = set()
    for run, cfg in target_configs.items():
        if cfg.get("arm") == "w0s" and "present_q" in cfg.get("eval_variants", []):
            seed = int(cfg["seed"])
            needed.add(seed)
            if seed not in by_seed:
                raise ValueError(f"falta q-run para {run} (seed {seed})")
            out[run] = by_seed[seed]
    extras = set(by_seed) - needed
    if extras:
        raise ValueError(f"q-runs sin W0-S present_q correspondiente: seeds {sorted(extras)}")
    return out


def requires_projectiles(configs):
    return any(cfg.get("enc_kind") == "prereg16" for cfg in configs.values())


def _variants(cfg):
    value = cfg.get("eval_variants", [])
    return [x for x in value.split(",") if x] if isinstance(value, str) else list(value)


def validate_final_model_set(target_configs, q_configs):
    """Valida el conjunto confirmatorio base sin exigir brazos condicionales ausentes."""
    if not target_configs:
        raise ValueError("el conjunto final no contiene modelos")
    bad_words = ("experimental", "explor", "diagnostic", "diagnóst", "smoke", "humo")
    groups = {}
    for run, cfg in target_configs.items():
        status = " ".join(str(cfg.get(key, "")) for key in ("_status", "status", "label")).lower()
        if any(word in status for word in bad_words):
            raise ValueError(f"run exploratorio no admisible en evaluación confirmatoria: {run}")
        for key, expected in (("anchor_stride", 4), ("precision", "fp32"), ("attn", "math")):
            if cfg.get(key) != expected:
                raise ValueError(f"{run}: {key}={cfg.get(key)!r}, se esperaba {expected!r}")
        if bool(cfg.get("tf32")):
            raise ValueError(f"{run}: TF32 no está permitido en el conjunto confirmatorio")
        key = (cfg.get("arm"), cfg.get("label") or cfg.get("arm"), float(cfg.get("data_frac", 1.0)),
               cfg.get("enc_kind"), str(cfg.get("init_encoder", "none")))
        seed = int(cfg["seed"])
        if seed in groups.setdefault(key, set()):
            raise ValueError(f"semilla duplicada en grupo {key}: {seed}")
        groups[key].add(seed)
    incomplete = {key: sorted(seeds) for key, seeds in groups.items() if len(seeds) < 3}
    if incomplete:
        raise ValueError(f"grupos con menos de 3 semillas (exploratorios): {incomplete}")

    target_q_by_seed = {}
    for run, cfg in target_configs.items():
        if cfg.get("arm") == "q":
            seed = int(cfg["seed"])
            target_q_by_seed.setdefault(seed, []).append(run)
    for run, cfg in q_configs.items():
        seed = int(cfg["seed"])
        if run not in target_q_by_seed.get(seed, []):
            raise ValueError(f"q-run auxiliar no forma parte del conjunto q evaluado: {run}")
    return dict(groups={str(key): sorted(seeds) for key, seeds in groups.items()},
                requires_projectiles=requires_projectiles({**target_configs, **q_configs}))


def validate_w0s_q_compatibility(target_configs, q_configs, q_for_run):
    for run, q_run in q_for_run.items():
        wcfg, qcfg = target_configs[run], q_configs[q_run]
        for key in ("enc_kind", "hist", "k"):
            if wcfg.get(key) != qcfg.get(key):
                raise ValueError(f"W0-S/q incompatibles para seed {wcfg.get('seed')}: {key} "
                                 f"{wcfg.get(key)!r} != {qcfg.get(key)!r}")


def validate_cache_model_contract(index, needs_projectiles, frozen_vocab_sha256=None, expected_train_games=None):
    fields = index.get("fields", {})
    if needs_projectiles and "projectiles" not in fields:
        raise ValueError("algún checkpoint prereg16 exige projectiles.npy sellado en la caché final")
    if frozen_vocab_sha256 and index.get("frozen_vocab_sha256") != frozen_vocab_sha256:
        raise ValueError("la caché no declara el vocabulario train congelado del final_run_plan")
    if expected_train_games is not None:
        got = layout_digest(index, ("train",))["games"]
        if got != expected_train_games:
            raise ValueError("la caché final no contiene exactamente el layout train congelado")


def layout_digest(index, splits=("train", "val")):
    rows = [{key: game[key] for key in ("sha1", "split", "stage", "start", "n")}
            for game in index.get("games", []) if game.get("split") in splits]
    if not rows:
        raise ValueError(f"layout sin partidas para splits {splits}")
    for previous, current in zip(rows, rows[1:]):
        if int(current["start"]) != int(previous["start"]) + int(previous["n"]):
            raise ValueError("layout de caché no contiguo")
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return dict(layout_sha256=IT.sha256_bytes(payload), n_games=len(rows),
                n_rows=sum(int(row["n"]) for row in rows), games=rows)


def validate_final_run_plan(plan, target_configs, checkpoint_hashes, train_vocab_hash, train_layout):
    if plan.get("schema") != "E1-final-run-plan-v1":
        raise ValueError("schema de final_run_plan inválido")
    if plan.get("independent_test_plan_sha256_lf") != IT.PLAN_HASH_LF:
        raise ValueError("final_run_plan no referencia el plan de test independiente fijado")
    vocab = plan.get("train_vocab", {})
    if vocab.get("sha256") != train_vocab_hash:
        raise ValueError("vocabulario train no coincide con final_run_plan")
    planned_layout = plan.get("train_layout", {})
    for key in ("index_sha256", "layout_sha256", "train_layout_sha256", "n_train_games", "n_val_games"):
        if key not in planned_layout:
            raise ValueError(f"final_run_plan no fija train_layout.{key}")
    for key in ("index_sha256", "layout_sha256", "train_layout_sha256", "n_train_games", "n_val_games"):
        if planned_layout[key] != train_layout[key]:
            raise ValueError(f"layout train/val no coincide en {key}")
    groups = plan.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("final_run_plan no contiene grupos activos")
    seen_runs, active_roles = set(), set()
    for group in groups:
        if group.get("status") != "active":
            raise ValueError("groups solo admite ramas activas; las omitidas van en omitted_conditionals")
        role = group.get("role")
        if not role or role in active_roles:
            raise ValueError(f"role activo vacío o duplicado: {role}")
        active_roles.add(role)
        required_seeds = list(map(int, group.get("required_seeds", [])))
        entries = group.get("runs", [])
        if sorted(required_seeds) != sorted(int(entry["seed"]) for entry in entries):
            raise ValueError(f"semillas/runs no coinciden en role {role}")
        required_samples = int(group.get("required_samples", 0))
        if role in ("G1-dyn", "G1-q") and required_samples < 30_000_000:
            raise ValueError(f"{role} no alcanza el presupuesto de 30/50M muestras")
        if role in ("G1-dyn", "G1-q") and len(set(required_seeds)) < 5:
            raise ValueError(f"{role} exige cinco semillas confirmatorias")
        if role == "G1-dyn" and group.get("arm") not in ("w0s", "w0s_direct"):
            raise ValueError("G1-dyn debe declarar la variante W0-S seleccionada")
        if role == "G1-q" and group.get("arm") != "q":
            raise ValueError("G1-q debe declarar el modelo q")
        if role in ("G1-dyn", "G1-q"):
            if len(required_seeds) != 5 or len(set(required_seeds)) != 5 or not set(required_seeds) <= set(range(7)):
                raise ValueError(f"{role}: selector de semillas no autorizado")
            missing = set(range(5)) - set(required_seeds)
            replacements = set(required_seeds) - set(range(5))
            if len(missing) != len(replacements) or not replacements <= {5, 6}:
                raise ValueError(f"{role}: reemplazos de semillas inválidos")
        for entry in entries:
            run = entry["run"]
            if run in seen_runs or run not in target_configs:
                raise ValueError(f"run duplicado o no solicitado en final_run_plan: {run}")
            seen_runs.add(run)
            cfg = target_configs[run]
            if role in ("G1-dyn", "G1-q") and cfg.get("enc_kind") != "prereg":
                raise ValueError(f"{role}: receta exploratoria no autorizada: {run}")
            if (cfg.get("arm") != group.get("arm") or (cfg.get("label") or cfg.get("arm")) != group.get("label")
                    or int(cfg["seed"]) != int(entry["seed"])):
                raise ValueError(f"config de checkpoint no coincide con role {role}: {run}")
            actual_samples = int(cfg.get("max_steps", 0)) * int(cfg.get("batch", 0))
            if actual_samples != required_samples:
                raise ValueError(f"muestras de {run}: {actual_samples} != {required_samples}")
            if entry.get("checkpoint_sha256") != checkpoint_hashes[run]:
                raise ValueError(f"hash de checkpoint no coincide en final_run_plan: {run}")
            seed = int(entry["seed"])
            if role in ("G1-dyn", "G1-q") and seed in (5, 6):
                replacement_for = entry.get("replacement_for")
                evidence_path = entry.get("replacement_evidence_path")
                evidence_sha = entry.get("replacement_evidence_sha256")
                if replacement_for not in missing or not entry.get("replacement_reason"):
                    raise ValueError(f"reemplazo no documentado para seed {seed}")
                if not evidence_path or not evidence_sha or E.sha256_file(evidence_path) != evidence_sha:
                    raise ValueError(f"evidencia de reemplazo alterada para seed {seed}")
                missing.remove(replacement_for)
        if role in ("G1-dyn", "G1-q") and missing:
            raise ValueError(f"faltan reemplazos documentados para seeds {sorted(missing)}")
    if not {"G1-dyn", "G1-q"} <= active_roles:
        raise ValueError("final_run_plan debe contener las puertas base G1-dyn y G1-q")
    dyn = next(group for group in groups if group.get("role") == "G1-dyn")
    if dyn.get("arm") == "w0s_direct":
        selection = plan.get("w0s_selection", {})
        evidence_path = selection.get("evidence_path")
        if selection.get("winner") != "anc" or not evidence_path or not selection.get("evidence_sha256"):
            raise ValueError("ANC exige evidencia previa de selección en val; por defecto se usa AR")
        if E.sha256_file(evidence_path) != selection["evidence_sha256"]:
            raise ValueError("evidencia previa de selección ANC alterada")
        evidence = IT.read_json(evidence_path)
        try:
            delta, threshold = float(evidence["delta"]), float(evidence["threshold"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("evidencia ANC no contiene delta y umbral numéricos") from exc
        if evidence.get("winner") != "anc" or not delta > threshold:
            raise ValueError("ANC no superó el umbral sellado en validación; corresponde AR")
    if seen_runs != set(target_configs):
        raise ValueError(f"final_run_plan no cubre exactamente --runs; faltan={sorted(set(target_configs)-seen_runs)}")
    omitted_roles = set()
    for item in plan.get("omitted_conditionals", []):
        role, reason = item.get("role"), item.get("reason")
        if not role or not reason or role in active_roles or role in omitted_roles:
            raise ValueError(f"omisión condicional inválida: {item}")
        omitted_roles.add(role)
        evidence_path = item.get("evidence_path")
        digest = item.get("evidence_sha256")
        if evidence_path:
            if not digest or E.sha256_file(evidence_path) != digest:
                raise ValueError(f"evidencia condicional alterada: {evidence_path}")
    return dict(active_roles=sorted(active_roles), omitted_roles=sorted(omitted_roles),
                train_vocab_path=vocab.get("path"))


def verify_final_run_plan(path, target_configs):
    IT._verify_sidecar(path)
    plan = IT.read_json(path)
    vocab_path = plan.get("train_vocab", {}).get("path")
    if vocab_path and not os.path.isabs(vocab_path):
        vocab_path = os.path.abspath(os.path.join(os.path.dirname(path), vocab_path))
        plan["train_vocab"]["path"] = vocab_path
    for item in plan.get("omitted_conditionals", []):
        evidence_path = item.get("evidence_path")
        if evidence_path and not os.path.isabs(evidence_path):
            item["evidence_path"] = os.path.abspath(os.path.join(os.path.dirname(path), evidence_path))
    for group in plan.get("groups", []):
        for entry in group.get("runs", []):
            evidence_path = entry.get("replacement_evidence_path")
            if evidence_path and not os.path.isabs(evidence_path):
                entry["replacement_evidence_path"] = os.path.abspath(
                    os.path.join(os.path.dirname(path), evidence_path))
    selection_path = plan.get("w0s_selection", {}).get("evidence_path")
    if selection_path and not os.path.isabs(selection_path):
        plan["w0s_selection"]["evidence_path"] = os.path.abspath(
            os.path.join(os.path.dirname(path), selection_path))
    if not vocab_path or not os.path.exists(vocab_path):
        raise ValueError("final_run_plan no referencia un vocabulario train existente")
    checkpoint_hashes = {run: E.sha256_file(T.ckpt_path(run)) for run in target_configs}
    layout_path = plan.get("train_layout", {}).get("index_path")
    if layout_path and not os.path.isabs(layout_path):
        layout_path = os.path.abspath(os.path.join(os.path.dirname(path), layout_path))
        plan["train_layout"]["index_path"] = layout_path
    if not layout_path or not os.path.exists(layout_path):
        raise ValueError("final_run_plan no referencia el index train/val usado para entrenamiento")
    index = IT.read_json(layout_path)
    full = layout_digest(index, ("train", "val"))
    train = layout_digest(index, ("train",))
    computed_layout = dict(index_sha256=E.sha256_file(layout_path), layout_sha256=full["layout_sha256"],
                           train_layout_sha256=train["layout_sha256"],
                           n_train_games=sum(g["split"] == "train" for g in full["games"]),
                           n_val_games=sum(g["split"] == "val" for g in full["games"]), train_games=train["games"])
    info = validate_final_run_plan(plan, target_configs, checkpoint_hashes, E.sha256_file(vocab_path),
                                   computed_layout)
    info["train_games"] = train["games"]
    info["train_layout_sha256"] = train["layout_sha256"]
    info["train_layout_index_path"] = layout_path
    return plan, info


def preflight_load_all_models(runs, vocab_path):
    with open(vocab_path, encoding="utf-8") as fh:
        vocab = json.load(fh)
    for run in runs:
        model, _ = load_run_model(run, vocab, "cpu")
        del model
    return vocab


def load_run_config(run):
    ck = torch.load(T.ckpt_path(run), map_location="cpu", weights_only=False)
    cfg = ck.get("config")
    if not isinstance(cfg, dict):
        raise ValueError(f"checkpoint sin config válida: {run}")
    return cfg


def load_run_model(run, voc, device):
    ck = torch.load(T.ckpt_path(run), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    a = argparse.Namespace(**cfg)
    V = DT.Vocab(voc, device="cpu")
    m = T.build_model(a, V, torch.zeros(12), torch.ones(12), torch.ones(12), torch.ones(len(a.offsets), 12))
    m.load_state_dict(ck["model"])
    if hasattr(m, "copy_bits"):
        m.vocab = DT.Vocab(voc, device=device)
    return m.to(device).eval(), a


def value_floor_from_cache(arrs, train_games):
    def episodes():
        for g in train_games:
            if g["split"] != "train":
                raise ValueError("el suelo de valor solo se ajusta en train")
            sl = slice(g["start"], g["start"] + g["n"])
            percent = arrs["percent"][sl]
            returns = DT.discounted_returns(DT.rewards_p0(arrs["action"][sl], percent)).astype("float32")
            yield arrs["stocks"][sl], percent, returns
    return T.fit_value_baseline(episodes())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-test", action="store_true", required=True)
    ap.add_argument("--cache-out", required=True)
    ap.add_argument("--independent-test-seal", required=True)
    ap.add_argument("--final-run-plan", required=True)
    ap.add_argument("--cache-integrity", default=None)
    ap.add_argument("--opening-record", default=IT.OPENING_DEFAULT, help=argparse.SUPPRESS)
    ap.add_argument("--parsed-dir", action="append", default=None,
                    help="directorios NPZ históricos y de la cohorte independiente al construir caché")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--q-run", action="append", default=[],
                    help="q-run auxiliar; repetir una vez por seed usada por W0-S present_q")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-batch", type=int, default=4096)
    a = ap.parse_args(argv)
    if len(set(a.runs)) != len(a.runs) or len(set(a.q_run)) != len(a.q_run):
        raise ValueError("runs duplicados en la línea de comandos")
    frozen_runs = a.runs + a.q_run
    check_frozen(frozen_runs)
    target_configs = {run: load_run_config(run) for run in a.runs}
    q_configs = {run: load_run_config(run) for run in a.q_run}
    q_for_run = associate_q_runs(target_configs, q_configs)
    model_set = validate_final_model_set(target_configs, q_configs)
    validate_w0s_q_compatibility(target_configs, q_configs, q_for_run)
    needs_projectiles = model_set["requires_projectiles"]
    final_run_plan, run_plan_info = verify_final_run_plan(a.final_run_plan, target_configs)
    train_vocab = preflight_load_all_models(frozen_runs, run_plan_info["train_vocab_path"])
    frozen_checkpoints = [T.ckpt_path(run) for run in frozen_runs]
    independent_seal = IT.verify_seal(a.independent_test_seal, require_committed_plan=True)
    if independent_seal["status"] not in ("full", "reduced"):
        raise E.TestSplitAccess("la cohorte independiente no alcanza el mínimo confirmatorio")
    identity = IT.opening_identity(a.independent_test_seal, a.final_run_plan, FROZEN,
                                   run_plan_info["train_layout_sha256"],
                                   E.sha256_file(run_plan_info["train_vocab_path"]), a.cache_out)
    IT.claim_opening(a.opening_record, identity)
    os.makedirs(a.out, exist_ok=True)
    if not os.path.exists(os.path.join(a.cache_out, "index.json")):
        cache_args = ["--out", a.cache_out, "--splits", "train", "--allow-test",
                      "--independent-test-seal", a.independent_test_seal,
                      "--frozen-vocab", run_plan_info["train_vocab_path"],
                      "--train-layout-index", run_plan_info["train_layout_index_path"],
                      "--opening-record", a.opening_record]
        if needs_projectiles:
            cache_args.append("--projectiles")
        for parsed_dir in a.parsed_dir or ():
            cache_args += ["--parsed-dir", parsed_dir]
        for checkpoint in frozen_checkpoints:
            cache_args += ["--frozen-checkpoint", checkpoint]
        BC.main(cache_args)
    cache_integrity = a.cache_integrity or os.path.join(a.cache_out, "independent_test_cache_integrity.json")
    _, cache_index = IT.verify_cache(a.cache_out, a.independent_test_seal, cache_integrity)
    validate_cache_model_contract(cache_index, needs_projectiles,
                                  E.sha256_file(run_plan_info["train_vocab_path"]),
                                  run_plan_info["train_games"])
    with open(os.path.join(a.cache_out, "vocab.json"), encoding="utf-8") as fh:
        if json.load(fh) != train_vocab:
            raise ValueError("vocab.json de caché no coincide con el vocabulario train del final_run_plan")
    arrs, games = DT.load_cache(a.cache_out, allow_test=True, context="final_eval", splits=("train", "test"),
                                independent_test_seal=a.independent_test_seal,
                                cache_integrity=cache_integrity, opening_record=a.opening_record)
    te = [g for g in games if g["split"] == "test"]
    if [g["sha1"] for g in te] != [g["sha1"] for g in independent_seal["games"]]:
        raise E.TestSplitAccess("la evaluación no recibió exactamente la cohorte independiente")
    tr = [g for g in games if g["split"] == "train"]
    floors_args = ["--cache", a.cache_out, "--eval-split", "test", "--allow-test", "--run-dir",
                   os.path.join(a.out, "floors_test"), "--independent-test-seal", a.independent_test_seal,
                   "--cache-integrity", cache_integrity, "--opening-record", a.opening_record]
    for checkpoint in frozen_checkpoints:
        floors_args += ["--frozen-checkpoint", checkpoint]
    FE.main(floors_args)
    voc = json.load(open(os.path.join(a.cache_out, "vocab.json"), encoding="utf-8"))
    cf = ("action", "action_frame", "airborne", "hitlag_left", "hitstun_left")
    commit = EV.CommitTable([{k: arrs[k][g["start"]:g["start"] + g["n"]] for k in cf} for g in tr], E.H_DYN)
    blk = DT.Block(arrs, te, device="cpu", keep_view=True)
    V = DT.Vocab(voc, device=a.device)
    q_models = {run: load_run_model(run, voc, a.device) for run in set(q_for_run.values())}
    test_returns = None
    for run in a.runs:
        model, cfg = load_run_model(run, voc, a.device)
        q_model, q_cfg = q_models.get(q_for_run.get(run), (None, None))
        if cfg.arm == "vhat":
            floor_lin = value_floor_from_cache(arrs, DT.subset_train(tr, cfg.data_frac))
            if test_returns is None:
                test_returns = DT.returns_tensor(blk)
        rec = EV.Recorder(FL.Vocab(voc), cfg.seed, commit)
        res = {}
        for reg in cfg.eval_regimes:
            ev = argparse.Namespace(**vars(cfg))
            ev.regime, ev.device, ev.eval_batch = reg, a.device, a.eval_batch
            nm = f"{cfg.label or cfg.arm}@{reg}"
            with T.sdpa_ctx(cfg.attn):
                if cfg.arm == "w0s":
                    qh = (reg == "I_human") if (q_cfg and q_cfg.regime == "mix") else bool(q_cfg and
                                                                                         q_cfg.regime == "I_human")
                    res[reg] = EV.eval_w0s(model, blk, V, rec, ev, name=nm, q_model=q_model, q_hide=qh)
                elif cfg.arm == "w0s_direct":
                    res[reg] = EV.eval_direct(model, blk, V, rec, ev, name=nm)
                elif cfg.arm in ("q", "bc"):
                    res[reg] = EV.eval_ctrl(model, blk, V, rec, ev, name=nm)
                elif cfg.arm == "w1l":
                    res[reg] = EV.eval_w1l(model, blk, V, rec, ev, name=nm)
                elif cfg.arm == "vhat":
                    res[reg] = EV.eval_vhat(model, blk, rec, ev, nm, test_returns, floor_lin)
                else:
                    raise ValueError(f"brazo desconocido: {cfg.arm}")
        d = os.path.join(a.out, os.path.basename(os.path.normpath(run)))
        os.makedirs(d, exist_ok=True)
        rec.write(d)
        E.dump_json(os.path.join(d, "eval_info.json"),
                    dict(split="independent_test", analysis="confirmatory", run=run,
                         q_run=q_for_run.get(run), independent_test_status=independent_seal["status"],
                         independent_test_cohort_sha256=independent_seal["cohort_sha256"],
                         final_run_plan_sha256=IT.sha256_file(a.final_run_plan),
                         active_roles=run_plan_info["active_roles"], omitted_roles=run_plan_info["omitted_roles"],
                         cache_requires_projectiles=needs_projectiles,
                         sensitivity="not_applicable_independent_test",
                         by_regime=res))
        print(json.dumps(dict(run=run, out=d)), flush=True)


if __name__ == "__main__":
    main()
