"""Generate portable, complete E1 reduced-campaign plans from the contract."""
from __future__ import annotations

import argparse
import hashlib
import json
import os

FAMILIES = {
    "q": ("q", "pilot/e1/configs/q.json", "pilot/e1/configs/q_prereg16.json"),
    "w0s_ar": ("w0s", "pilot/e1/configs/w0s_ar_reduced.json", "pilot/e1/configs/w0s_ar_prereg16.json"),
    "w1l": ("w1l", "pilot/e1/configs/w1l_reduced.json", "pilot/e1/configs/w1l_prereg16.json"),
}


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def command(ctx, config, run_id, arm, seed, steps, projectiles=False, no_eval=False, extra=(), threads=1):
    argv = [ctx["python"], "-X", "utf8", "pilot/e1/train.py", "--config", config,
            "--cache", ctx["cache"], "--runs-root", ctx["runs_root"], "--name", run_id,
            "--label", run_id, "--arm", arm, "--seed", str(seed), "--max-steps", str(steps),
            "--batch", "1024", "--precision", "fp32", "--attn", "math", "--data-device", "cpu",
            "--anchor-stride", "4", "--threads", str(threads), "--log-every", "100"]
    if projectiles:
        argv += ["--projectiles", ctx["projectiles"]]
    if no_eval:
        argv.append("--no-eval")
    return argv + list(extra)


def run(ctx, run_id, phase, family, architecture, seed, steps, config, *, no_eval=False, extra=(),
        calibration=None, projected_seconds=None, upper_seconds=None):
    alt = architecture == "prereg16_items"
    arm = FAMILIES.get(family, (family, None, None))[0]
    inputs = {"code": ctx["code_sha256"], "config": ctx["config_hashes"][config],
              "cache_index": ctx["cache_index_sha256"]}
    if alt:
        inputs["projectiles"] = ctx["projectiles_sha256"]
    threads = ctx["calibration_threads"] if phase == "recalibration" else ctx["execution_threads"]
    row = {"id": run_id, "phase": phase, "arm": arm, "family": family,
            "architecture": architecture, "seed": seed, "steps": steps, "batch": 1024,
            "command": command(ctx, config, run_id, arm, seed, steps, alt, no_eval, extra, threads)}
    if calibration: row["calibration"] = calibration
    if projected_seconds is not None: row["projected_seconds"] = projected_seconds
    if upper_seconds is not None: row["upper_seconds"] = upper_seconds
    return row


def plans(ctx):
    cost = ctx["cost"]
    headroom = 1 + float(cost["alternative_rate_slowdown_headroom_fraction"])
    calibration = []
    for family, (arm, base_cfg, alt_cfg) in FAMILIES.items():
        key = {"q": "q", "w0s_ar": "w0", "w1l": "w1"}[family]
        est = float(cost["rates"][key]["seconds_per_step"]) * 2000
        calibration.append(run(ctx, f"cal_alt_{family}_s0", "recalibration", family,
                               "prereg16_items", 0, 2000, alt_cfg, no_eval=True,
                               projected_seconds=est, upper_seconds=est * headroom))

    profiling = []
    for family, (_, base_cfg, alt_cfg) in FAMILIES.items():
        key = {"q": "q", "w0s_ar": "w0", "w1l": "w1"}[family]
        est = float(cost["rates"][key]["seconds_per_step"]) * 2000
        for architecture, config in (("prereg_base", base_cfg), ("prereg16_items", alt_cfg)):
            profiling.append(run(ctx, f"profile_4090_{family}_{architecture}_s0", "runpod_profiling",
                                 family, architecture, 0, 2000, config, no_eval=True,
                                 projected_seconds=est, upper_seconds=est * headroom))

    main = []
    for family, (_, base_cfg, alt_cfg) in FAMILIES.items():
        for seed in range(5):
            order = (("prereg_base", base_cfg), ("prereg16_items", alt_cfg))
            if seed % 2:
                order = tuple(reversed(order))
            for architecture, config in order:
                rid = f"main_{family}_{architecture}_s{seed}"
                extra = ()
                if family == "w0s_ar":
                    extra = ("--q-run", f"${{run_dir:main_q_{architecture}_s{seed}}}")
                per_run = cost["components"]["main"]["arms"][family]["hours"] * 3600 / 10
                main.append(run(ctx, rid, "main", family, architecture, seed, 4883, config, extra=extra,
                                calibration=f"main:{family}:{architecture}", projected_seconds=per_run,
                                upper_seconds=per_run * headroom))

    heads = []
    for source in ("w0s_ar", "w1l"):
        for architecture in ("prereg_base", "prereg16_items"):
            config = ("pilot/e1/configs/head_frozen_prereg16.json" if architecture == "prereg16_items"
                      else "pilot/e1/configs/head_frozen_reduced.json")
            for seed in range(5):
                encoder = f"main_{source}_{architecture}_s{seed}"
                for task in ("bc", "q", "vhat"):
                    rid = f"head_{task}_{source}_{architecture}_s{seed}"
                    heads.append(run(ctx, rid, "heads", task, architecture, seed, 4883, config,
                                     extra=("--init-encoder", f"${{run_dir:{encoder}}}", "--freeze-encoder"),
                                     projected_seconds=cost["components"]["frozen_heads"]["hours"] * 3600 / 60,
                                     upper_seconds=cost["components"]["frozen_heads"]["hours"] * 3600 / 60 * headroom))

    controls = []
    for seed in range(5):
        controls.append(run(ctx, f"control_bc_e0_s{seed}", "controls", "bc", "prereg_base", seed,
                            4883, "pilot/e1/configs/bc_e2e.json",
                            projected_seconds=cost["components"]["controls"]["hours"] * 3600 / 35,
                            upper_seconds=cost["components"]["controls"]["hours"] * 3600 / 35 * headroom))
    for architecture in ("prereg_base", "prereg16_items"):
        config = ("pilot/e1/configs/head_frozen_prereg16.json" if architecture == "prereg16_items"
                  else "pilot/e1/configs/head_frozen_reduced.json")
        for seed in range(5):
            for task in ("bc", "q", "vhat"):
                rid = f"control_erand_{task}_{architecture}_s{seed}"
                controls.append(run(ctx, rid, "controls", task, architecture, seed, 4883, config,
                                    extra=("--freeze-encoder",),
                                    projected_seconds=cost["components"]["controls"]["hours"] * 3600 / 35,
                                    upper_seconds=cost["components"]["controls"]["hours"] * 3600 / 35 * headroom))

    common = {"schema": "E1-reduced-campaign-plan-v1", "campaign": "e1_reduced_predictability",
              "cache_splits": ["train", "val"], "execution_profile": ctx["execution_profile"]}
    if ctx["execution_profile"] == "runpod-linux-e1-v1":
        common["preflight_receipt"] = ctx["preflight_receipt"]
    cal_common = {**common, "execution_profile": ctx["calibration_profile"]}
    if ctx["calibration_profile"] == "runpod-linux-e1-v1":
        cal_common["preflight_receipt"] = ctx["preflight_receipt"]
    else:
        cal_common.pop("preflight_receipt", None)
    return {
        "calibration": {**cal_common, "phase_scope": "calibration_only", "phase_budget_hours": 1.90,
                        "runs": calibration},
        "runpod_profiling": {**common, "execution_profile": "runpod-linux-e1-v1",
                             "authorization_status": ("ready_for_seal" if ctx["profiling_stop_seconds"]
                                                      and ctx["runpod_hourly_usd"] else "pending_cost_authorization"),
                             "phase_scope": "runpod_profiling", "expected_gpu": "NVIDIA GeForce RTX 4090",
                             "expected_torch": "2.9.1+cu128", "purchase_authorized": False,
                             "required_authorization_env": "RUNPOD_AUTHORIZED=YES",
                             "required_authorized_user_env": "RUNPOD_AUTHORIZED_BY",
                             "required_network_volume_env": "RUNPOD_NETWORK_VOLUME_ID",
                             "wall_clock_started_epoch_path": "/workspace/runpod/pod_started_epoch",
                             "provider_stop_after_seconds": ctx["profiling_stop_seconds"],
                             "wall_clock_scope": "entire Pod lifetime including setup, extraction, preflight and profiling",
                             "offer_rule": "reject if actual USD/hour exceeds usd_per_hour",
                             "historical_ceiling_eur": 35.0,
                             "historical_ceiling_check": "max_cost_usd=3.00 is numerically below EUR 35; no FX claim",
                             "phase_stop_seconds": ctx["profiling_stop_seconds"],
                             "usd_per_hour": ctx["runpod_hourly_usd"],
                             "max_cost_usd": ((ctx["runpod_hourly_usd"] * ctx["profiling_stop_seconds"] / 3600)
                                              if ctx["runpod_hourly_usd"] and ctx["profiling_stop_seconds"] else None),
                             "phase_budget_hours": (ctx["profiling_stop_seconds"] / 3600
                                                    if ctx["profiling_stop_seconds"] else None),
                             "runs": profiling},
        "main": {**common, "phase_scope": "main", "runs": main},
        "heads": {**common, "phase_scope": "heads", "runs": heads},
        "controls": {**common, "phase_scope": "controls", "runs": controls},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--projectiles", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default="python")
    ap.add_argument("--execution-profile", choices=("local-windows-e1-v1", "runpod-linux-e1-v1"), required=True)
    ap.add_argument("--calibration-profile", choices=("local-windows-calibration-v1", "runpod-linux-e1-v1"), required=True)
    ap.add_argument("--preflight-receipt", default="/workspace/runpod/preflight_receipt.json")
    ap.add_argument("--profiling-stop-seconds", type=float)
    ap.add_argument("--runpod-hourly-usd", type=float)
    ap.add_argument("--cache-index-sha256", required=True)
    ap.add_argument("--projectiles-sha256", required=True)
    ap.add_argument("--code-sha256", required=True)
    ap.add_argument("--cost-contract", required=True)
    ap.add_argument("--compute-log", required=True)
    args = ap.parse_args(argv)
    config_paths = sorted({p for v in FAMILIES.values() for p in v[1:]} | {
        "pilot/e1/configs/head_frozen_prereg16.json", "pilot/e1/configs/head_frozen_reduced.json",
        "pilot/e1/configs/bc_e2e.json"})
    with open(args.cost_contract, encoding="utf-8") as fh: cost = json.load(fh)
    ctx = vars(args) | {"cost": cost,
                        "calibration_threads": 4,
                        "execution_threads": 4,
                        "config_hashes": {p: file_hash(os.path.join(args.repo_root, p)) for p in config_paths}}
    os.makedirs(args.out, exist_ok=True)
    generated = plans(ctx)
    artifacts = dict(generated)
    artifacts["calibration_plan"] = generated["calibration"]
    artifacts["runpod_profiling_plan"] = generated["runpod_profiling"]
    artifacts["execution_plan"] = {**{k: v for k, v in generated["main"].items() if k != "runs"},
                                   "phase_scope": "full_campaign",
                                   "runs": generated["main"]["runs"] + generated["heads"]["runs"]
                                           + generated["controls"]["runs"]}
    artifacts["calibration_budget"] = {
        "schema": "E1-calibration-budget-v1", "phase": "calibration_only",
        "observed": cost["observed"], "compute_log_sha256": file_hash(args.compute_log),
        "projected_total_hours": cost["projected_total_hours"],
        "components": {"alternative_recalibration": cost["components"]["alternative_recalibration"]},
        "phase_budget_hours": 1.90, "soft_limit_hours": 75.0, "hard_limit_hours": 80.0,
        "admission": {"allowed": False, "reasons": ["requires calibration-only execution seal"]},
    }
    artifacts["calibration"] = {"schema": "E1-reduced-calibration-v1",
                                "status": "awaiting_alternative_recalibration", "rates": {}}
    for name, value in artifacts.items():
        path = os.path.join(args.out, f"{name}.json")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(value, fh, ensure_ascii=False, indent=2); fh.write("\n")
    print(json.dumps({name: len(value["runs"]) for name, value in generated.items()}))


if __name__ == "__main__":
    main()
