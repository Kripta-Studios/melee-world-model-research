"""Fail-closed, between-run controller for the sealed reduced E1 campaign.

Launch is opt-in.  The default validates and reports only.  ``train.py`` has no
checkpoint-resume CLI, so interrupted processes are retried as new attempts.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

SOFT_LIMIT_HOURS = 75.0
HARD_LIMIT_HOURS = 80.0
SEALED_TEXT_SUFFIXES = {".py", ".json", ".jsonl", ".md", ".txt", ".csv", ".toml", ".yaml", ".yml", ".sh"}


class GateError(RuntimeError):
    pass


class PlanError(ValueError):
    pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sealed_sha256(path):
    """Hash de los bytes LF canónicos usados por execution_seal en Windows/Linux."""
    if Path(path).suffix.lower() in SEALED_TEXT_SUFFIXES or Path(path).name == ".gitattributes":
        with open(path, "rb") as fh:
            data = fh.read().decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
        return hashlib.sha256(data).hexdigest()
    return sha256(path)


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def now_utc():
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def verify_seal(seal_path, root):
    if not os.path.isfile(seal_path):
        raise GateError(f"required seal missing: {seal_path}")
    seal = load(seal_path)
    if seal.get("schema") != "E1-reduced-predictability-seal-v1":
        raise GateError("unsupported seal schema")
    if seal.get("status") != "SEALED":
        raise GateError("seal status is not SEALED")
    commit = seal.get("git_commit")
    files = seal.get("files")
    if not commit or not files:
        raise GateError("seal requires commit and files")
    if seal.get("code_sha256") != seal.get("snapshot", {}).get("sha256"):
        raise GateError("code_sha256 differs from sealed snapshot")
    if isinstance(files, dict):
        files = [{"path": p, "sha256": h} for p, h in files.items()]
    if not isinstance(files, list):
        raise GateError("seal files must be a mapping or list")
    root = os.path.abspath(root)
    for row in files:
        rel, expected = row.get("path"), str(row.get("sha256", "")).lower()
        target = os.path.abspath(os.path.join(root, rel or ""))
        if not rel or len(expected) != 64 or os.path.commonpath([root, target]) != root:
            raise GateError("invalid sealed path/hash")
        if not os.path.isfile(target):
            raise GateError(f"sealed file missing: {rel}")
        if sealed_sha256(target).lower() != expected:
            raise GateError(f"hash mismatch for sealed file: {rel}")
    seal["verified_commit"] = commit
    seal["verified_files"] = [os.path.abspath(os.path.join(root, row["path"])) for row in files]
    bindings = seal.get("bindings", {})
    if set(bindings) != {"contract", "plan", "calibration", "runner"}:
        raise GateError("seal requires exact runtime bindings")
    sealed_names = {row["path"] for row in files}
    if any(value not in sealed_names for value in bindings.values()):
        raise GateError("sealed binding is absent from files")
    seal["verified_bindings"] = {k: os.path.abspath(os.path.join(root, v)) for k, v in bindings.items()}
    return seal


def require_sealed_inputs(seal, *paths):
    verified = {os.path.normcase(os.path.abspath(p)) for p in seal["verified_files"]}
    missing = [p for p in paths if os.path.normcase(os.path.abspath(p)) not in verified]
    if missing:
        raise GateError(f"runtime input is not bound to seal: {missing}")


def require_exact_bindings(seal, *, contract, plan, calibration):
    actual = {"contract": contract, "plan": plan, "calibration": calibration,
              "runner": os.path.abspath(__file__)}
    for role, path in actual.items():
        if os.path.normcase(os.path.abspath(path)) != os.path.normcase(seal["verified_bindings"][role]):
            raise GateError(f"runtime {role} differs from sealed binding")


def verify_checkout(seal, root):
    """Bind a local checkout to the commit recorded by the seal."""
    if not os.path.isdir(os.path.join(root, ".git")):
        snapshot = seal.get("snapshot", {})
        snap_path = snapshot.get("path")
        if (not snap_path or len(str(snapshot.get("sha256", ""))) != 64
                or len(str(snapshot.get("manifest_sha256", ""))) != 64):
            raise GateError("no git checkout and no sealed snapshot identity")
        target = os.path.abspath(os.path.join(root, snap_path))
        if os.path.commonpath([os.path.abspath(root), target]) != os.path.abspath(root):
            raise GateError("sealed snapshot path escapes checkout root")
        if sha256(target) != snapshot["sha256"]:
            raise GateError("snapshot hash differs from sealed snapshot identity")
        return "sealed_snapshot"
    got = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                         capture_output=True, text=True).stdout.strip()
    if got != seal["verified_commit"]:
        raise GateError(f"checkout HEAD {got} differs from sealed commit {seal['verified_commit']}")
    return got


def validate_calibration_bindings(plan, calibration):
    rates = calibration.get("rates", calibration)
    for run in plan["runs"]:
        key = run.get("calibration")
        if not key:
            continue
        if key not in rates:
            raise GateError(f"missing calibration: {key}")
        expected = run.get("input_hashes", {})
        measured = rates[key].get("input_hashes", calibration.get("input_hashes", {}))
        if not expected or measured != expected:
            raise GateError(f"calibration inputs/hashes differ for {run['id']}")


def authorize_execution_profile(plan, seal):
    profile = plan.get("execution_profile")
    if not profile or profile not in seal.get("authorized_execution_profiles", []):
        raise GateError("execution profile is not authorized by seal")
    if profile != "runpod-linux-e1-v1":
        return None
    path = plan.get("preflight_receipt")
    if not path or not os.path.isfile(path):
        raise GateError("fresh RunPod preflight receipt is required")
    receipt = load(path)
    if receipt.get("status") != "PASS" or receipt.get("execution_profile", receipt.get("profile")) != profile:
        raise GateError("RunPod preflight receipt did not pass for authorized profile")
    if plan.get("expected_gpu") and plan["expected_gpu"].lower() not in str(receipt.get("gpu", "")).lower():
        raise GateError("RunPod preflight GPU differs from profiling plan")
    if plan.get("expected_torch") and str(receipt.get("torch")) != str(plan["expected_torch"]):
        raise GateError("RunPod preflight torch differs from profiling plan")
    if plan.get("phase_scope") == "runpod_profiling":
        if os.environ.get("RUNPOD_AUTHORIZED") != "YES":
            raise GateError("RUNPOD_AUTHORIZED=YES is required")
        if not os.environ.get("RUNPOD_AUTHORIZED_BY") or not os.environ.get("RUNPOD_NETWORK_VOLUME_ID"):
            raise GateError("authorized user and network volume are required")
        try:
            actual_price = float(os.environ["RUNPOD_ACTUAL_USD_PER_HOUR"])
        except (KeyError, ValueError) as exc:
            raise GateError("RUNPOD_ACTUAL_USD_PER_HOUR is required") from exc
        if actual_price > float(plan.get("usd_per_hour") or 0):
            raise GateError("RunPod offer exceeds sealed USD/hour maximum")
    stamp = receipt.get("generated_utc", receipt.get("utc"))
    try:
        when = dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as exc:
        raise GateError("RunPod preflight receipt has invalid timestamp") from exc
    if (dt.datetime.now(dt.timezone.utc) - when).total_seconds() > 3600:
        raise GateError("RunPod preflight receipt is older than one hour")
    return sha256(path)


def flag(argv, name):
    try:
        return argv[argv.index(name) + 1]
    except (ValueError, IndexError):
        return None


def resolve_command(argv):
    """Expand only whole-token ${NAME} placeholders from the launch environment."""
    out = []
    for value in argv:
        if value.startswith("${") and value.endswith("}") and value.count("${") == 1:
            name = value[2:-1]
            if not name or name not in os.environ:
                raise GateError(f"required launch environment variable is missing: {name}")
            value = os.environ[name]
        out.append(value)
    return out


def resolve_run_references(argv, rows):
    completed = {str(r.get("run_id")): r.get("run_dir") for r in rows if r.get("status") == "completed"}
    out = []
    for value in argv:
        if value.startswith("${run_dir:") and value.endswith("}"):
            run_id = value[len("${run_dir:"):-1]
            if not completed.get(run_id):
                raise GateError(f"required dependency is not completed: {run_id}")
            value = completed[run_id]
        out.append(value)
    return out


def validate_plan(plan):
    if not plan.get("campaign") or not plan.get("runs"):
        raise PlanError("plan requires campaign and runs")
    if sorted(plan.get("cache_splits", [])) != ["train", "val"]:
        raise PlanError("cache_splits must be exactly train and val")
    seen = set()
    required = ("id", "arm", "architecture", "seed", "phase", "steps", "batch", "command")
    for run in plan["runs"]:
        missing = [key for key in required if key not in run]
        if missing:
            raise PlanError(f"run missing fields: {missing}")
        if run["id"] in seen:
            raise PlanError(f"duplicate run id: {run['id']}")
        seen.add(run["id"])
        argv = run["command"]
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
            raise PlanError("command must be an argv list")
        joined = " ".join(argv).lower().replace("\\", "/")
        forbidden = ("--allow-test", "final_eval.py", "/test/", "split=test", "--eval-split test")
        if any(word in joined for word in forbidden):
            raise PlanError("test access is forbidden")
        if not any(x.replace("\\", "/").endswith("pilot/e1/train.py") for x in argv):
            raise PlanError("only pilot/e1/train.py is allowed")
        if flag(argv, "--anchor-stride") != "4":
            raise PlanError("anchor stride must be 4")
        if int(flag(argv, "--max-steps") or -1) != int(run["steps"]):
            raise PlanError("steps disagree with command")
        if int(flag(argv, "--batch") or -1) != int(run["batch"]):
            raise PlanError("batch disagrees with command")
        expected_threads = 4 if plan.get("execution_profile") in (
            "local-windows-calibration-v1", "local-windows-e1-v1", "runpod-linux-e1-v1") else 1
        if int(flag(argv, "--threads") or -1) != expected_threads:
            raise PlanError(f"commands must use {expected_threads} CPU threads for this execution profile")
    return plan


def read_jsonl(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def projected_seconds(run, calibration):
    calibration = calibration.get("rates", calibration)
    if run.get("calibration") in calibration:
        cal = calibration[run["calibration"]]
        rate = cal.get("seconds_per_step_upper", cal.get("seconds_per_step"))
        if rate is None:
            return None
        base = float(rate) * int(run["steps"])
    elif run.get("projected_seconds") is not None:
        base = float(run["projected_seconds"])
    elif run.get("upper_seconds") is not None:
        base = float(run["upper_seconds"])
    else:
        return None
    return base + float(run.get("eval_reserve_seconds", 0)) + float(run.get("retry_reserve_seconds", 0))


def admission_decision(plan, calibration, contract, rows):
    limits = contract.get("limits", {})
    soft = float(contract.get("soft_limit_hours", limits.get("soft_limit_hours", 75)))
    hard = float(contract.get("hard_limit_hours", limits.get("hard_limit_hours", 80)))
    if (soft, hard) != (75.0, 80.0):
        raise GateError("contract limits must be exactly 75/80 h")
    observed_obj = contract.get("observed", {})
    baseline = float(contract.get("observed_hours", observed_obj.get("hours", 0)) or 0)
    baseline_dirs = {str(x).replace("\\", "/").lower() for x in observed_obj.get("run_dirs", [])}
    # Only add processes not already included in the authoritative sealed baseline.
    new_rows = [r for r in rows if str(r.get("run_dir", "")).replace("\\", "/").lower() not in baseline_dirs]
    actual_new = sum(float(r.get("process_seconds") or 0) for r in new_rows
                     if r.get("status") in ("completed", "failed", "hard_stopped", "phase_stopped")) / 3600
    wall_elapsed = max((float(r.get("process_seconds") or 0) for r in rows
                        if r.get("run_id") == "__phase_wall_clock__"), default=0.0)
    actual_new = max(actual_new, wall_elapsed / 3600)
    completed = {r.get("run_id") for r in rows if r.get("status") == "completed"}
    pending = [r for r in plan["runs"] if r["id"] not in completed]
    estimates = [projected_seconds(r, calibration) for r in pending]
    bounded_phase = plan.get("phase_scope") in ("calibration_only", "runpod_profiling")
    reasons = [] if bounded_phase else list(contract.get("admission", {}).get("reasons", []))
    allowed = True if bounded_phase else contract.get("admission", {}).get("allowed") is True
    if not allowed and not bounded_phase:
        reasons.append("sealed cost contract does not admit launch")
    if any(r.get("status") == "starting" for r in rows):
        allowed = False
        reasons.append("ledger has an unadjudicated starting attempt")
    if any(x is None for x in estimates):
        allowed = False
        reasons.append("one or more pending runs are unquantified")
    other = float(contract.get("other_planned_hours", 0) or 0)
    observed = baseline + actual_new
    local = observed + other + sum(x or 0 for x in estimates) / 3600
    sealed = contract.get("projected_total_hours")
    if (sealed is None or contract.get("unquantified")) and not bounded_phase:
        allowed = False
        reasons.append("sealed total is incomplete or has unquantified work")
    forecast = max(local, float(sealed)) if sealed is not None else local
    if bounded_phase:
        phase_budget = float(plan.get("phase_budget_hours") or 0)
        upper_total = sum(float(r.get("upper_seconds", 0)) for r in pending) / 3600
        if phase_budget <= 0 or (plan.get("phase_scope") == "calibration_only" and upper_total > phase_budget):
            allowed = False
            reasons.append("calibration upper bounds exceed sealed phase budget")
        base_cal = float(contract.get("components", {}).get("alternative_recalibration", {}).get("hours", 0))
        forecast = max(local, float(sealed or 0) - base_cal + upper_total)
    phase_ids = {x["id"] for x in plan["runs"]}
    phase_used_seconds = (wall_elapsed if wall_elapsed else
                          sum(float(r.get("process_seconds") or 0) for r in rows if r.get("run_id") in phase_ids))
    phase_stop, max_cost, hourly = (plan.get("phase_stop_seconds"), plan.get("max_cost_usd"),
                                    plan.get("usd_per_hour"))
    if plan.get("phase_scope") == "runpod_profiling":
        if plan.get("authorization_status") != "ready_for_seal" or not phase_stop or not max_cost or not hourly:
            allowed = False
            reasons.append("RunPod profiling cost/time authorization is incomplete")
        elif phase_used_seconds + (float(pending[0].get("upper_seconds", 0)) if pending else 0) > float(phase_stop):
            allowed = False
            reasons.append("next profiling run could cross phase time stop")
        projected_phase_seconds = phase_used_seconds + sum(float(r.get("upper_seconds", 0)) for r in pending)
        projected_cost = (min(float(phase_stop or projected_phase_seconds), projected_phase_seconds)
                          / 3600 * float(hourly or 0))
        if max_cost and projected_cost > float(max_cost):
            allowed = False
            reasons.append("projected profiling cost exceeds authorized cost stop")
    if forecast > soft:
        allowed = False
        reasons.append(f"forecast total {forecast:.6f} h exceeds soft limit 75 h")
    if observed >= soft:
        allowed = False
        reasons.append(f"observed total {observed:.6f} h reached stop limit 75 h")
    nxt = pending[0] if pending else None
    upper = float(nxt.get("upper_seconds", 0)) / 3600 if nxt else 0
    if nxt and upper <= 0:
        upper = float(projected_seconds(nxt, calibration) or 0) / 3600
    if nxt and (upper <= 0 or observed + upper > hard):
        allowed = False
        reasons.append("next run upper bound could cross hard limit 80 h")
    return {"allowed": allowed, "reasons": sorted(set(reasons)), "observed_hours": observed,
            "projected_remaining_hours": sum(x or 0 for x in estimates) / 3600,
            "other_planned_hours": other, "forecast_total_hours": forecast,
            "soft_limit_hours": soft, "hard_limit_hours": hard,
            "next_run_id": nxt["id"] if nxt else None, "next_run_upper_hours": upper,
            "phase_remaining_seconds": (float(phase_stop) - phase_used_seconds) if phase_stop else None,
            "projected_phase_cost_usd": (min(float(phase_stop or float("inf")), phase_used_seconds + sum(
                                         float(r.get("upper_seconds", 0)) for r in pending))
                                         / 3600 * float(hourly)) if hourly else None}


def run_next(plan, decision, rows, *, launch, executor):
    if not decision["allowed"]:
        status = "blocked_projection" if any("forecast" in x for x in decision["reasons"]) else "blocked_gate"
        return {"status": status, **decision}
    if decision["next_run_id"] is None:
        return {"status": "complete", **decision}
    if not launch:
        return {"status": "dry_run", **decision}
    run = next(r for r in plan["runs"] if r["id"] == decision["next_run_id"])
    return {"status": "launched", "result": executor(run), **decision}


def completed_receipt(run, run_dir, attempt, started_utc, ended_utc):
    timing_path = os.path.join(run_dir, "timing.json")
    timing = load(timing_path)
    steps, batch = int(timing["steps"]), int(timing["batch"])
    if (steps, batch) != (int(run["steps"]), int(run["batch"])):
        raise GateError("timing steps/batch disagree with plan")
    config_path = os.path.join(run_dir, "config.json")
    config = load(config_path) if os.path.isfile(config_path) else {}
    return {"campaign": run.get("campaign"), "run_id": run["id"],
            "run_dir": str(run_dir).replace("\\", "/"), "arm": run["arm"],
            "architecture": run["architecture"], "seed": run["seed"], "phase": run["phase"],
            "command": run["command"], "input_hashes": run.get("input_hashes", {}),
            "preflight_receipt_sha256": run.get("preflight_receipt_sha256"),
            "start_utc": started_utc, "end_utc": ended_utc,
            "process_seconds": float(timing["total_seconds"]), "train_seconds": timing.get("train_seconds"),
            "eval_seconds": timing.get("eval_seconds"), "steps": steps, "batch": batch,
            "samples": steps * batch, "last_batch_size": batch,
            "sample_accounting": "one full fixed-size batch per completed train.py step",
            "precision": config.get("precision", flag(run["command"], "--precision")),
            "attn": config.get("attn", flag(run["command"], "--attn")), "tf32": bool(config.get("tf32", False)),
            "gpu": config.get("env", {}).get("gpu"), "driver": config.get("env", {}).get("driver"),
            "temperature_start_c": run.get("temperature_start_c"), "temperature_end_c": run.get("temperature_end_c"),
            "thermal_slowdown": run.get("thermal_slowdown"), "peak_vram_mib": timing.get("vram_peak_alloc_mb"),
            "peak_rss_mib": timing.get("peak_rss_mb"), "status": "completed", "attempt": attempt,
            "retry_of": f"{run['id']}#{attempt - 1}" if attempt > 1 else None,
            "timing_sha256": sha256(timing_path)}


def write_atomic(path, value, jsonl=False):
    parent = os.path.dirname(os.path.abspath(path)); os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="e1_campaign_", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            if jsonl:
                for row in value: fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            else:
                json.dump(value, fh, ensure_ascii=False, indent=2); fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp): os.unlink(tmp)
        raise


def _new_run_dir(run, before):
    root, name = flag(run["command"], "--runs-root"), flag(run["command"], "--name")
    if not root or not name or not os.path.isdir(root):
        raise GateError("command requires existing --runs-root and --name")
    found = [str(p) for p in Path(root).glob(f"{name}_*") if str(p) not in before and p.is_dir()]
    if len(found) != 1:
        raise GateError(f"expected one new run directory, found {len(found)}")
    return found[0]


def _launch_one(run, decision, cwd, started_utc):
    root = flag(run["command"], "--runs-root")
    before = {str(p) for p in Path(root).glob("*")} if root and os.path.isdir(root) else set()
    started = time.monotonic()
    proc = subprocess.Popen(run["command"], cwd=cwd, shell=False)
    stop_reason = None
    while proc.poll() is None:
        elapsed_h = (time.monotonic() - started) / 3600
        if decision["observed_hours"] + elapsed_h >= decision["hard_limit_hours"]:
            stop_reason = "hard_cap"
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        elif (decision.get("phase_remaining_seconds") is not None
              and time.monotonic() - started >= decision["phase_remaining_seconds"]):
            stop_reason = "phase_cap"
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        else:
            time.sleep(2)
    return proc.returncode, stop_reason, started_utc, now_utc(), started, before


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--contract", required=True)
    ap.add_argument("--seal", required=True)
    ap.add_argument("--seal-root", default=".")
    ap.add_argument("--ledger", required=True, help="external per-attempt JSONL")
    ap.add_argument("--summary", required=True, help="small regenerable evidence JSON")
    ap.add_argument("--launch", action="store_true", help="launch exactly one admitted run")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    seal = verify_seal(args.seal, args.seal_root)
    require_sealed_inputs(seal, args.plan, args.calibration, args.contract)
    require_exact_bindings(seal, contract=args.contract, plan=args.plan, calibration=args.calibration)
    verify_checkout(seal, os.path.abspath(args.seal_root))
    plan = validate_plan(load(args.plan))
    calibration, contract, rows = load(args.calibration), load(args.contract), read_jsonl(args.ledger)
    if plan.get("phase_scope") == "runpod_profiling":
        clock_path = plan.get("wall_clock_started_epoch_path")
        if not clock_path or not os.path.isfile(clock_path):
            if args.launch:
                raise GateError("Pod wall-clock start marker is required")
        else:
            try:
                phase_elapsed = max(0.0, time.time() - float(Path(clock_path).read_text().strip()))
            except (OSError, ValueError) as exc:
                raise GateError("invalid Pod wall-clock start marker") from exc
            rows = rows + [{"run_id": "__phase_wall_clock__", "status": "phase_setup",
                            "process_seconds": phase_elapsed, "run_dir": None}]
    validate_calibration_bindings(plan, calibration)
    preflight_sha256 = authorize_execution_profile(plan, seal) if args.launch else None
    if args.launch and plan.get("phase_scope") not in seal.get("authorized_phases", []):
        raise GateError("campaign phase is not authorized by seal")
    decision = admission_decision(plan, calibration, contract, rows)
    summary = {"generated_utc": now_utc(), "campaign": plan["campaign"],
               "seal_commit": seal["verified_commit"], "mode": "launch_one" if args.launch else "dry_run",
               **decision, "resume_scope": "between runs only; interrupted runs become new attempts"}
    write_atomic(args.summary, summary)
    if not args.launch or not decision["allowed"] or not decision["next_run_id"]:
        print(json.dumps(summary, ensure_ascii=False))
        return 0 if decision["allowed"] else 2
    run = next(r for r in plan["runs"] if r["id"] == decision["next_run_id"])
    run = {**run, "campaign": plan["campaign"], "preflight_receipt_sha256": preflight_sha256}
    run["command"] = resolve_command(resolve_run_references(run["command"], rows))
    attempts = [r for r in rows if r.get("run_id") == run["id"]]
    attempt = len(attempts) + 1
    start_utc = now_utc()
    starting = {"campaign": plan["campaign"], "run_id": run["id"], "attempt": attempt,
                "retry_of": f"{run['id']}#{attempt - 1}" if attempt > 1 else None,
                "command": run["command"], "start_utc": start_utc, "status": "starting",
                "process_seconds": None, "preflight_receipt_sha256": preflight_sha256}
    write_atomic(args.ledger, rows + [starting], jsonl=True)
    code, stop_reason, start_utc, end_utc, started, before = _launch_one(
        run, decision, args.seal_root, start_utc)
    if code == 0 and not stop_reason:
        receipt = completed_receipt(run, _new_run_dir(run, before), attempt, start_utc, end_utc)
    else:
        receipt = {"campaign": plan["campaign"], "run_id": run["id"], "attempt": attempt,
                   "retry_of": f"{run['id']}#{attempt - 1}" if attempt > 1 else None,
                   "command": run["command"], "start_utc": start_utc, "end_utc": end_utc,
                   "preflight_receipt_sha256": preflight_sha256,
                   "process_seconds": time.monotonic() - started,
                   "status": ({"hard_cap": "hard_stopped", "phase_cap": "phase_stopped"}.get(stop_reason)
                              if stop_reason else "failed"), "stop_reason": stop_reason, "exit_code": code,
                   "samples": None, "last_batch_size": None,
                   "note": "partial progress not inferred; train.py has no checkpoint-resume CLI"}
    write_atomic(args.ledger, rows + [receipt], jsonl=True)
    print(json.dumps(receipt, ensure_ascii=False))
    return 0 if receipt["status"] == "completed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
