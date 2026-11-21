"""Proyector reproducible del presupuesto E1 (preregistro + REP + humo EST)."""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

MODEL_STEPS, HEAD_STEPS, BATCH = 48_828, 9_766, 1_024


def inventory():
    """103 runs fijos, sin contar dos veces checkpoints del 100 % reutilizados."""
    return [
        dict(name="cal_arch_q", stage="calibration", kind="q", runs=1, steps=2_000, completed="q_cal"),
        dict(name="cal_arch_w0", stage="calibration", kind="w0", runs=1, steps=2_000, completed="w0_cal"),
        dict(name="cal_arch_w1", stage="calibration", kind="w1", runs=1, steps=2_000, completed="w1_cal"),
        dict(name="cal_w1_collapse_math_flash", stage="calibration", kind="w1", runs=4, steps=4_883),
        dict(name="cal_w1_lambda_sweep", stage="calibration", kind="w1", runs=5, steps=9_766),
        dict(name="q_100", stage="core", kind="q", runs=5, steps=MODEL_STEPS),
        dict(name="w0_100", stage="core", kind="w0", runs=5, steps=MODEL_STEPS),
        dict(name="w1_100", stage="jepa", kind="w1", runs=5, steps=MODEL_STEPS),
        dict(name="anc_100", stage="anc", kind="anc", runs=3, steps=MODEL_STEPS),
        dict(name="anc_100_if_selected", stage="anc_conditional", kind="anc", runs=2, steps=MODEL_STEPS,
             conditional=True),
        dict(name="jepa_bc_heads_100", stage="jepa", kind="head_bc", runs=10, steps=HEAD_STEPS),
        dict(name="jepa_q_heads_100", stage="jepa", kind="head_q", runs=10, steps=HEAD_STEPS),
        dict(name="jepa_vhat_heads_100", stage="jepa", kind="head_vhat", runs=10, steps=HEAD_STEPS),
        dict(name="bc_e0_100", stage="policy", kind="bc_e0", runs=5, steps=HEAD_STEPS),
        dict(name="rep_pretraining_10", stage="rep", kind="pretrain_pair", runs=6, steps=MODEL_STEPS,
             split_kinds={"w0": 3, "w1": 3}),
        dict(name="rep_bc_heads_10", stage="rep", kind="head_bc", runs=6, steps=HEAD_STEPS),
        dict(name="rep_e0b_10_100", stage="rep", kind="e0b", runs=6, steps=None),
        dict(name="descriptive_pretraining_30", stage="descriptive_30", kind="pretrain_pair", runs=2,
             steps=MODEL_STEPS, split_kinds={"w0": 1, "w1": 1}),
        dict(name="descriptive_bc_heads_30", stage="descriptive_30", kind="head_bc", runs=2, steps=HEAD_STEPS),
        dict(name="descriptive_e0b_30", stage="descriptive_30", kind="e0b", runs=1, steps=None),
        dict(name="e0_10_30", stage="descriptive", kind="bc_e0", runs=6, steps=HEAD_STEPS),
        dict(name="erand_10_30_100", stage="descriptive", kind="erand", runs=9, steps=HEAD_STEPS),
    ]


def e0b_steps(w1_steps, head_steps, w1_flops, head_flops, e0_flops):
    """Igualdad literal del preregistro: FLOPs(E0b) = FLOPs(pretraining) + FLOPs(cabeza)."""
    return math.ceil((w1_steps * w1_flops + head_steps * head_flops) / e0_flops)


def e0b_steps_train_py(w1_steps, head_steps, w1_flops, e0_flops):
    """Implementación actual: HEAD_STEPS E0 completos + ceil(FLOPs pretraining / FLOPs E0)."""
    return head_steps + math.ceil(w1_steps * w1_flops / e0_flops)


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def find_run(smoke, arm=None, label=None):
    return next(r for r in smoke["runs"] if (arm is None or r["arm"] == arm)
                and (label is None or r.get("label") == label))


def cal_rate(path):
    if not path or not os.path.exists(path):
        return None
    x = load(path)
    result = x.get("result", x)
    ms = result.get("step_ms_mean", result.get("step_ms_mean_overall"))
    return dict(seconds_per_step=float(ms) / 1_000, evidence="REP", source=os.path.abspath(path),
                warning=x.get("diagnostics", {}).get("interpretation"))


def rate_table(smoke_path, q_cal, w0_cal=None, w1_cal=None):
    smoke = load(smoke_path)
    def est(row, warning="humo 20/6; extrapolación EST"):
        return dict(seconds_per_step=row["step_ms_mean"] / 1_000, evidence="EST", source=smoke_path,
                    warning=warning)
    bc1, bc2 = find_run(smoke, label="bc_E1"), find_run(smoke, label="bc_E1S")
    return {
        "q": cal_rate(q_cal),
        "w0": cal_rate(w0_cal) or est(find_run(smoke, arm="w0s")),
        "w1": cal_rate(w1_cal) or est(find_run(smoke, arm="w1l")),
        "anc": est(find_run(smoke, arm="w0s_direct")),
        "head_bc": est(max((bc1, bc2), key=lambda x: x["step_ms_mean"]), "proxy BC congelada del humo"),
        "head_q": est(find_run(smoke, arm="q"), "proxy q extremo a extremo; cabeza congelada sin medir"),
        "head_vhat": est(find_run(smoke, label="vhat_E0"), "proxy Vhat extremo a extremo; cabeza sin medir"),
        "bc_e0": est(find_run(smoke, label="bc_E0")),
        "erand": est(find_run(smoke, label="bc_Erand")),
        "e0b": est(find_run(smoke, label="bc_E0b")),
    }


def consumed(path):
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    valid = [r for r in rows if isinstance(r.get("process_seconds"), (int, float))]
    return dict(hours=sum(r["process_seconds"] for r in valid) / 3_600, runs=len(valid),
                total_records=len(rows), missing=[r.get("run") for r in rows if r not in valid])


def project_rows(rates, completed, smoke_path, model_steps=MODEL_STEPS, include_30=True,
                 include_conditional=False):
    smoke = load(smoke_path)
    w1, head, e0 = find_run(smoke, arm="w1l"), find_run(smoke, label="bc_E1"), find_run(smoke, label="bc_E0")
    matched_literal = e0b_steps(model_steps, HEAD_STEPS, w1["flops_per_step"], head["flops_per_step"],
                                e0["flops_per_step"])
    matched_legacy = e0b_steps_train_py(model_steps, HEAD_STEPS, w1["flops_per_step"], e0["flops_per_step"])
    matched = matched_literal
    out = []
    for base in inventory():
        if base.get("conditional") and not include_conditional:
            continue
        if base["stage"] == "descriptive_30" and not include_30:
            continue
        row = dict(base)
        runs = 0 if row.get("completed") in completed else row["runs"]
        steps = matched if row["kind"] == "e0b" else (model_steps if row["steps"] == MODEL_STEPS else row["steps"])
        if row["kind"] == "pretrain_pair":
            hours = sum(n * steps * rates[k]["seconds_per_step"] / 3_600 for k, n in row["split_kinds"].items())
            evidence = "+".join(sorted({rates[k]["evidence"] for k in row["split_kinds"]}))
        else:
            hours = runs * steps * rates[row["kind"]]["seconds_per_step"] / 3_600
            evidence = rates[row["kind"]]["evidence"]
        row.update(remaining_runs=runs, projected_steps_per_run=steps, samples_per_run=steps * BATCH,
                   hours=hours, evidence=evidence)
        if row["kind"] == "e0b":
            row["preregistered_literal_steps"] = matched_literal
            row["legacy_extra_steps_avoided"] = matched_legacy - matched_literal
        out.append(row)
    return out


def build(args):
    rates = rate_table(args.smoke, args.q_cal, args.w0_cal, args.w1_cal)
    if rates["q"] is None:
        raise ValueError("falta CAL-01 q REP")
    completed = {key for key, path in (("q_cal", args.q_cal), ("w0_cal", args.w0_cal), ("w1_cal", args.w1_cal))
                 if path and os.path.exists(path)}
    used = consumed(args.compute_log)
    specs = {
        "full_fixed": (MODEL_STEPS, True, False),
        "full_if_anc_selected": (MODEL_STEPS, True, True),
        "cut_30_and_no_extra_anc": (MODEL_STEPS, False, False),
        "cut_30_30M_and_no_extra_anc": (29_297, False, False),
    }
    scenarios = {}
    for name, (steps, inc30, inc_cond) in specs.items():
        rows = project_rows(rates, completed, args.smoke, steps, inc30, inc_cond)
        remaining = sum(r["hours"] for r in rows)
        total = remaining + used["hours"]
        scenarios[name] = dict(remaining_hours=remaining, total_with_known_consumed=total,
                               planned_runs=sum(r["runs"] for r in rows),
                               remaining_runs=sum(r["remaining_runs"] for r in rows),
                               planned_samples=sum(r["runs"] * r["samples_per_run"] for r in rows),
                               remaining_samples=sum(r["remaining_runs"] * r["samples_per_run"] for r in rows),
                               rows=rows,
                               fits_70_projection=total <= 70, fits_80_hard=total <= 80)
    return dict(sources=dict(preregistration="evidence/E1/preregistration.json", smoke=args.smoke,
                             q_cal=args.q_cal, w0_cal=args.w0_cal, w1_cal=args.w1_cal,
                             compute_log=args.compute_log), rates=rates, consumed_known=used,
                calibration_status=dict(
                    q="REP disponible",
                    w0="REP disponible" if "w0_cal" in completed else "pendiente; se usa EST de humo",
                    w1="REP disponible" if "w1_cal" in completed else "pendiente; se usa EST de humo",
                    blocker=args.calibration_blocker),
                inventory_runs_fixed=103, inventory_runs_conditional=2, scenarios=scenarios,
                execution_stages=["E1-P", "suelos CPU", "q×5 + W0-S-AR×5", "anc×3 (+2 solo si gana)",
                                  "W1-L×5 + cabezas G1-jepa", "BC E0×5", "G1-rep 10/100",
                                  "E1b", "descriptivos 30 %"],
                missing_measurements=[k for k, value in rates.items() if value["evidence"] != "REP"],
                e0b_contract="fórmula confirmatoria corregida: ceil((FLOPs pretraining + FLOPs cabeza congelada) "
                             "/ FLOPs por paso E0b); sin ambas mediciones no se admite confirmatorio",
                unquantified=["evaluación final/test y bootstrap", "E1b final", "reintentos por divergencia",
                              "registros compute_log sin process_seconds"],
                bf16="NO se proyecta ahorro: falta medición comparable; BF16 es el último recorte sellado")


def write(result, out_json, out_md):
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False); fh.write("\n")
    labels = {"full_fixed": "Plan fijo (anc 3, incluye 30 %)",
              "full_if_anc_selected": "Si anc gana (+2 semillas)",
              "cut_30_and_no_extra_anc": "Sin 30 %, anc exploratorio (3)",
              "cut_30_30M_and_no_extra_anc": "Anterior + modelos 50 M→30 M"}
    lines = ["# Proyección verificable del presupuesto E1", "",
             f"GPU ya registrada: **{result['consumed_known']['hours']:.2f} h** en "
             f"{result['consumed_known']['runs']} procesos medidos.", "",
             "| Escenario | Restante | Total conocido | ≤70 h | ≤80 h |", "|---|---:|---:|:---:|:---:|"]
    for key, label in labels.items():
        s = result["scenarios"][key]
        lines.append(f"| {label} | {s['remaining_hours']:.2f} h | {s['total_with_known_consumed']:.2f} h | "
                     f"{'sí' if s['fits_70_projection'] else 'no'} | {'sí' if s['fits_80_hard'] else 'no'} |")
    full = result["scenarios"]["full_fixed"]
    stages = defaultdict(float)
    for row in full["rows"]: stages[row["stage"]] += row["hours"]
    best = result["scenarios"]["cut_30_30M_and_no_extra_anc"]
    decision = ("El plan cabe bajo los recortes sellados previos a BF16."
                if best["fits_80_hard"] else
                "El plan no cabe ni tras quitar 30 %, dejar anc en 3 semillas y bajar modelos a 30 M. "
                "Como BF16 no está medido, antes de lanzar el confirmatorio el usuario debe ampliar el tope o "
                "aprobar una enmienda de protocolo que reduzca brazos/semillas/muestras más allá del orden sellado.")
    lines += ["", "## Lectura", "",
              f"Inventario: **103 runs fijos + 2 condicionales**. Total fijo conocido: "
              f"**{full['total_with_known_consumed']:.2f} h**, antes de lo no cuantificado.", "",
              f"Plan fijo: {full['planned_samples']/1e9:.3f} mil millones de muestras-paso; quedan "
              f"{full['remaining_runs']} runs y {full['remaining_samples']/1e9:.3f} mil millones tras CAL completadas.", "",
              "Restante por etapa: " + ", ".join(f"{k}={v:.2f} h" for k, v in stages.items()) + ".", "",
              "`REP` = CAL-01 exacto en caché completa. `EST` = humo 20/6 o proxy declarado.",
              "Estado CAL-01: q=" + result["calibration_status"]["q"] + "; W0=" +
              result["calibration_status"]["w0"] + "; W1=" + result["calibration_status"]["w1"] + ".",
              (("Bloqueo de calibración: " + result["calibration_status"]["blocker"] + ".")
               if result["calibration_status"]["blocker"] else
               "W0/W1 se sustituirán por REP cuando existan timings válidos."),
              "E0b usa la igualdad literal corregida de FLOPs; sin medir pretraining y cabeza no se admite confirmatorio.",
              "**No se atribuye ahorro a BF16**: no hay medición comparable.", "",
              "Ejecución escalonada: " + " → ".join(result["execution_stages"]) + ".", "",
              f"**Decisión de presupuesto:** {decision}", "",
              "Falta cuantificar: " + "; ".join(result["unquantified"]) + "."]
    with open(out_md, "w", encoding="utf-8") as fh: fh.write("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", default="evidence/E1/code_smoke/summary.json")
    ap.add_argument("--q-cal", default="evidence/E1/calibration/cal01_q_provisional.json")
    ap.add_argument("--w0-cal"); ap.add_argument("--w1-cal")
    ap.add_argument("--compute-log", default="evidence/E1/compute_log.jsonl")
    ap.add_argument("--calibration-blocker")
    ap.add_argument("--out-json", default="evidence/E1/calibration/budget_projection.json")
    ap.add_argument("--out-md", default="evidence/E1/calibration/BUDGET_PROJECTION.md")
    a = ap.parse_args(argv); result = build(a); write(result, a.out_json, a.out_md)
    print(json.dumps({k: round(v["total_with_known_consumed"], 3) for k, v in result["scenarios"].items()}, indent=2))


if __name__ == "__main__": main()
