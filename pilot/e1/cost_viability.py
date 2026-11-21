"""Conservative CPU-only admission guard for the reduced E1 GPU campaign.

This does not launch training and never opens test data. Rates use complete
process time (including periodic validation/checkpoint work), not only the
instrumented training-step window.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

MODEL_STEPS_REDUCED = 29_297       # ceil(30,000,000 / 1,024)
HEAD_STEPS = 9_766                 # preregistered 10 M / 1,024
SEEDS = 5


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def norm(path):
    return os.path.abspath(path).replace("\\", "/").lower().rstrip("/")


def measured_rate(run_dir: str, min_steps: int = 1_000) -> dict:
    timing = load(os.path.join(run_dir, "timing.json"))
    config = load(os.path.join(run_dir, "config.json"))
    steps = int(timing.get("steps", 0))
    total = float(timing.get("total_seconds", 0))
    if steps < min_steps or total <= 0:
        raise ValueError(f"CAL demasiado corta/inválida: {run_dir} ({steps} pasos, {total}s)")
    if not str(config.get("device", "")).startswith("cuda"):
        raise ValueError(f"CAL no GPU: {run_dir}")
    cache = config.get("cache")
    if cache and os.path.isfile(os.path.join(cache, "index.json")):
        idx = load(os.path.join(cache, "index.json"))
        if idx.get("contains_test") or "test" in idx.get("splits", []):
            raise ValueError(f"CAL abrió test: {run_dir}")
    return dict(run_dir=os.path.abspath(run_dir).replace("\\", "/"), steps=steps,
                total_seconds=total, train_seconds=float(timing.get("train_seconds", total)),
                seconds_per_step=total / steps, train_seconds_per_step=float(timing.get("train_seconds", total)) / steps,
                basis="timing.json.total_seconds / steps", includes_periodic_validation=config.get("val_every_frac", 0) > 0,
                no_final_eval=bool(config.get("no_eval")), gpu=config.get("env", {}).get("gpu"),
                peak_vram_mib=timing.get("vram_peak_alloc_mb"))


def measured_head_rate(run_dir: str, min_steps: int = 1) -> dict:
    rate = measured_rate(run_dir, min_steps)
    config = load(os.path.join(run_dir, "config.json"))
    if not config.get("freeze_encoder") or config.get("init_encoder") in (None, "none"):
        raise ValueError(f"no es una cabeza sobre encoder preentrenado congelado: {run_dir}")
    rate.update(encoder_forward_included=True,
                encoder_forward_basis="TaskBase.encode executes model.enc under torch.no_grad when freeze_encoder")
    return rate


def observed_union(compute_log: str, measured_runs: list[dict]) -> dict:
    with open(compute_log, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    seconds = {}
    sources = {}
    for row in rows:
        if isinstance(row.get("process_seconds"), (int, float)) and row.get("run_dir"):
            key = norm(row["run_dir"])
            seconds[key] = float(row["process_seconds"])
            sources[key] = "compute_log"
    for rate in measured_runs:
        key = norm(rate["run_dir"])
        if key not in seconds:
            seconds[key] = float(rate["total_seconds"])
            sources[key] = "CAL timing added because absent from compute_log"
    missing = [row.get("run") or row.get("run_dir") or row.get("id") for row in rows
               if not isinstance(row.get("process_seconds"), (int, float))]
    return dict(hours=sum(seconds.values()) / 3_600, run_dirs=sorted(seconds), sources=sources,
                compute_log_records=len(rows), quantified_processes=len(seconds),
                unquantified_records=missing)


def project(rates: dict, observed_hours: float, model_steps: int, seeds: int, head_rates: dict,
            soft_limit: float, hard_limit: float, head_steps: int = HEAD_STEPS) -> dict:
    core_items = {kind: dict(runs=seeds, steps_per_run=model_steps,
                             hours=seeds * model_steps * rates[kind]["seconds_per_step"] / 3_600)
                  for kind in ("q", "w0", "w1")}
    core_hours = sum(x["hours"] for x in core_items.values())
    unquantified = ["anc×3", "E0/Erand/E0b", "final val/test evaluation and bootstrap", "E1b",
                    "retries/divergence", "remaining E1-P sweeps"]
    frozen = dict(hours=None, runs=36, steps_per_run=head_steps,
                  note="16 BC (10 JEPA + 6 rep), 10 q, 10 Vhat; every run executes frozen encoder forward")
    if "bc" in head_rates and "q" in head_rates:
        bc, q = head_rates["bc"]["seconds_per_step"], head_rates["q"]["seconds_per_step"]
        vhat_proxy = max(bc, q)
        frozen.update(hours=(16 * head_steps * bc + 10 * head_steps * q + 10 * head_steps * vhat_proxy) / 3_600,
                      vhat_rate_proxy="max(measured frozen BC, measured frozen q)")
    else:
        unquantified.append("36 frozen heads (awaiting comparable BC and q calibration)")
    known = observed_hours + core_hours + (frozen["hours"] or 0)
    reasons = []
    if observed_hours >= hard_limit:
        reasons.append(f"observed GPU time reaches hard limit {hard_limit:g} h")
    if known > soft_limit:
        reasons.append(f"known lower bound exceeds soft limit {soft_limit:g} h")
    if unquantified:
        reasons.append("projection is incomplete; unquantified work remains")
    return dict(components=dict(observed=dict(hours=observed_hours),
                                core_reduced=dict(hours=core_hours, arms=core_items),
                                frozen_heads=frozen),
                known_lower_bound_hours=known, projected_total_hours=None,
                unquantified=unquantified,
                admission=dict(allowed=not reasons, reasons=reasons,
                               soft_limit_hours=soft_limit, hard_limit_hours=hard_limit))


def reduced_inventory(contract: dict) -> dict:
    training, hc = contract["training"], contract["heads_and_controls"]
    return dict(main_runs=int(training["main_runs"]), steps_per_main_run=int(training["steps_per_run"]),
                families=list(training["families"]), seeds=len(training["seeds"]),
                frozen_head_runs=int(hc["frozen_heads"]["runs"]),
                frozen_head_steps=int(hc["frozen_heads"]["steps"]),
                control_runs=int(hc["bc_e0_runs"]) + int(hc["erand_runs"]),
                bc_e0_runs=int(hc["bc_e0_runs"]), erand_runs=int(hc["erand_runs"]))


def project_reduced_contract(contract: dict, rates: dict, observed_hours: float,
                             alternative_rates: dict) -> dict:
    """Project the separate reduced-predictability contract literally.

    Until paid alternative CAL exists, base CAL is an explicit proxy for the
    alternative arm. Contract EST values cover heads, controls and reserves.
    """
    inv = reduced_inventory(contract)
    key = {"q": "q", "w0s_ar": "w0", "w0": "w0", "w1l": "w1", "w1": "w1"}
    runs_per_family = inv["main_runs"] // len(inv["families"])
    base_runs_per_family = inv["seeds"]
    main, base_only_hours = {}, 0.0
    for family in inv["families"]:
        k = key[family]
        base_rate = rates[k]["seconds_per_step"]
        alt_rate = alternative_rates.get(k, rates[k])["seconds_per_step"]
        hours = inv["seeds"] * inv["steps_per_main_run"] * (base_rate + alt_rate) / 3_600
        base_hours = base_runs_per_family * inv["steps_per_main_run"] * base_rate / 3_600
        main[family] = dict(runs=runs_per_family, base_runs=inv["seeds"], alternative_runs=inv["seeds"],
                            steps_per_run=inv["steps_per_main_run"], hours=hours,
                            alternative_rate_evidence="REP" if k in alternative_rates else "EST proxy=base CAL")
        base_only_hours += base_hours
    recal_steps = int(contract["recalibration"]["steps"])
    recal_hours = sum(recal_steps * alternative_rates.get(key[f], rates[key[f]])["seconds_per_step"] / 3_600
                      for f in contract["recalibration"]["families"])
    initial = contract["initial_budget_hours"]
    components = dict(
        observed=dict(hours=observed_hours, evidence="REP ledger + deduplicated CAL"),
        main=dict(hours=sum(x["hours"] for x in main.values()), arms=main),
        alternative_recalibration=dict(hours=recal_hours, runs=len(contract["recalibration"]["families"]),
                                       evidence="REP" if len(alternative_rates) == 3 else "EST proxy=base CAL"),
        frozen_heads=dict(hours=float(initial["frozen_heads_EST"]), runs=inv["frozen_head_runs"], evidence="EST"),
        controls=dict(hours=float(initial["controls_EST"]), runs=inv["control_runs"], evidence="EST"),
        evaluation_bootstrap_reserve=dict(hours=float(initial["evaluation_bootstrap_reserve"]), evidence="RESERVE"),
        failure_thermal_reserve=dict(hours=float(initial["failure_thermal_reserve"]), evidence="RESERVE"))
    projected = sum(x["hours"] for x in components.values())
    measured_base_lower = observed_hours + base_only_hours
    stops = contract["stops"]
    margin = float(stops["projection_stop_hours"]) - projected
    alternative_proxy_hours = components["main"]["hours"] / 2 + recal_hours
    slowdown_headroom = margin / alternative_proxy_hours if alternative_proxy_hours > 0 else None
    reasons = []
    if projected > float(stops["projection_stop_hours"]):
        reasons.append(f"projected total exceeds projection stop {stops['projection_stop_hours']} h")
    if observed_hours >= float(stops["projection_stop_hours"]):
        reasons.append(f"observed time reaches launch stop {stops['projection_stop_hours']} h")
    if contract.get("status") != "SEALED":
        reasons.append("reduced contract is not sealed")
    support = contract.get("implementation_gate", {}).get("current_support", {})
    if support and not all(support.values()):
        reasons.append("implementation gate is incomplete")
    if len(alternative_rates) != len(contract["recalibration"]["families"]):
        reasons.append("mandatory alternative recalibration is missing")
    uncertainty = ["alternative main-arm rates use base CAL until paid recalibration",
                   "60 frozen heads use contract EST; no valid frozen-head CAL exists",
                   "35 controls use contract EST", "evaluation and failure/thermal terms are reserves"]
    return dict(inventory=inv, components=components, measured_base_arm_lower_bound_hours=measured_base_lower,
                projected_total_hours=projected, known_lower_bound_hours=measured_base_lower,
                budget_margin_to_projection_stop_hours=margin,
                alternative_rate_slowdown_headroom_fraction=slowdown_headroom,
                uncertainty=uncertainty,
                admission=dict(allowed=not reasons, reasons=reasons,
                               soft_limit_hours=float(stops["projection_stop_hours"]),
                               hard_limit_hours=float(stops["absolute_cap_hours"])))


def write_report(result, path):
    c = result["components"]
    original = result["scenarios"]["original_preregistered_30m"]
    lines = ["# Viabilidad independiente del coste reducido E1", "",
             "Escenario autoritativo: `evidence/E1/reduced_predictability/contract.json` (campaña separada, "
             "propuesta y todavía no sellada).", "",
             f"- GPU observada y deduplicada: **{c['observed']['hours']:.2f} h**.",
             f"- 30 runs principales (4.883 pasos): **{c['main']['hours']:.2f} h**.",
             f"- Recalibración alternativa q/W0/W1: **{c['alternative_recalibration']['hours']:.2f} h** "
             f"({c['alternative_recalibration']['evidence']}).",
             f"- 60 cabezas congeladas: **{c['frozen_heads']['hours']:.2f} h EST**; 35 controles: "
             f"**{c['controls']['hours']:.2f} h EST**.",
             f"- Reservas evaluación/bootstrap y fallos/térmica: "
             f"**{c['evaluation_bootstrap_reserve']['hours'] + c['failure_thermal_reserve']['hours']:.2f} h**.",
             f"- Proyección completa previa a CAL alternativa: **{result['projected_total_hours']:.2f} h**.",
             f"- Margen hasta stop de 75 h: **{result['budget_margin_to_projection_stop_hours']:.2f} h**; "
             f"las tasas alternativas de runs principales+CAL solo pueden ser aproximadamente "
             f"**{100*result['alternative_rate_slowdown_headroom_fraction']:.1f} %** más lentas que el proxy base "
             "antes de consumirlo (sin contar desviaciones de heads/controles).",
             f"- Límite inferior medido antes de CAL pagada (observado + cinco runs base/familia): "
             f"**{result['known_lower_bound_hours']:.2f} h**.", "",
             "`freeze_encoder` evita gradientes del encoder, pero no su forward: cada cabeza vuelve a ejecutar E "
             "bajo `torch.no_grad`. Las tasas usan `timing.json.total_seconds / steps`, por lo que incluyen "
             "selección periódica en val y overhead del proceso observado.", "",
             "## Admisión", "",
             f"**{'PERMITIDA' if result['admission']['allowed'] else 'BLOQUEADA'}**", ""]
    lines += [f"- {reason}." for reason in result["admission"]["reasons"]]
    lines += ["", "## Incertidumbre antes de CAL alternativa", ""] + [f"- {x}." for x in result["uncertainty"]]
    lines += ["", "## Escenario original, no autoritativo para esta campaña", "",
              f"El recorte de 30 M del preregistro original da una cota inferior de "
              f"**{original['known_lower_bound_hours']:.2f} h** antes de heads/evaluación. Se conserva solo como "
              "diagnóstico y no debe confundirse con el contrato reducido de 4.883 pasos."]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def parse_pairs(values):
    out = {}
    for value in values:
        if "=" not in value:
            raise ValueError("se esperaba NAME=RUN_DIR")
        name, path = value.split("=", 1)
        out[name] = path
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", action="append", default=[], metavar="ARM=RUN_DIR")
    ap.add_argument("--head-cal", action="append", default=[], metavar="HEAD=RUN_DIR")
    ap.add_argument("--compute-log", default="evidence/E1/compute_log.jsonl")
    ap.add_argument("--contract", default="evidence/E1/reduced_predictability/contract.json")
    ap.add_argument("--model-steps", type=int, default=MODEL_STEPS_REDUCED)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--soft-limit", type=float, default=75)
    ap.add_argument("--hard-limit", type=float, default=80)
    ap.add_argument("--out-json", default="evidence/E1/calibration/cost_viability.json")
    ap.add_argument("--out-md", default="evidence/E1/calibration/COST_VIABILITY.md")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    cal_paths = parse_pairs(args.cal)
    if set(cal_paths) != {"q", "w0", "w1"}:
        ap.error("--cal exige exactamente q=, w0= y w1=")
    rates = {name: measured_rate(path) for name, path in cal_paths.items()}
    head_rates = {name: measured_head_rate(path) for name, path in parse_pairs(args.head_cal).items()}
    observed = observed_union(args.compute_log, [*rates.values(), *head_rates.values()])
    original = project(rates, observed["hours"], args.model_steps, args.seeds, head_rates,
                       args.soft_limit, args.hard_limit)
    contract = load(args.contract)
    reduced = project_reduced_contract(contract, rates, observed["hours"], alternative_rates={})
    if observed["unquantified_records"]:
        reduced["uncertainty"].append(
            f"{len(observed['unquantified_records'])} ledger processes lack process_seconds: "
            + ", ".join(observed["unquantified_records"]))
    result = dict(**reduced, contract=dict(path=args.contract, schema=contract.get("schema"),
                                            status=contract.get("status")),
                  observed=observed, rates=rates, head_rates=head_rates,
                  scenarios=dict(reduced_contract={k: v for k, v in reduced.items()},
                                 original_preregistered_30m=original),
                  assumptions=dict(no_test_opened=True, total_is_precal_projection=True,
                                   original_diagnostic_model_steps=args.model_steps,
                                   original_diagnostic_seeds=args.seeds))
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False); fh.write("\n")
    write_report(result, args.out_md)
    print(json.dumps({"known_lower_bound_hours": result["known_lower_bound_hours"],
                      "projected_total_hours": result["projected_total_hours"],
                      "admission": result["admission"]}, indent=2))
    if args.check and not result["admission"]["allowed"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
