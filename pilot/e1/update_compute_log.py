"""Upsert the E1 GPU-process ledger from run directories without losing rows.

Completed durations/VRAM come only from ``timing.json``. Directory timestamps
are host-local Europe/Madrid and are converted to UTC. Runs without timing stay
explicitly unquantified.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import tempfile
from zoneinfo import ZoneInfo

LOCAL_TZ = ZoneInfo("Europe/Madrid")
STAMP = re.compile(r"_(\d{8}-\d{6})$")


def _path(path: str) -> str:
    if re.match(r"^[A-Za-z]:[/\\]", path):
        return path.replace("\\", "/")
    return os.path.abspath(path).replace("\\", "/")


def _json(path: str) -> dict | None:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _utc(value: dt.datetime) -> str:
    return value.astimezone(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _start_from_name(run_dir: str) -> dt.datetime | None:
    match = STAMP.search(os.path.basename(run_dir.rstrip("/\\")))
    if not match:
        return None
    local = dt.datetime.strptime(match.group(1), "%Y%m%d-%H%M%S").replace(tzinfo=LOCAL_TZ)
    return local.astimezone(dt.timezone.utc)


def _arg(cmd: list[str], name: str, value) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        if value:
            cmd.append(name)
        return
    if isinstance(value, list):
        value = ",".join(map(str, value))
    cmd += [name, str(value)]


def reconstructed_command(config: dict) -> str:
    """Compact reproducible effective command, explicitly not claimed literal."""
    cmd = ["$PY", "-X", "utf8", "pilot/e1/train.py"]
    if config.get("config"):
        _arg(cmd, "--config", config["config"])
    for key, flag in (("arm", "--arm"), ("cache", "--cache"), ("runs_root", "--runs-root"),
                      ("name", "--name"), ("label", "--label"), ("seed", "--seed"),
                      ("enc_kind", "--enc-kind"), ("batch", "--batch"), ("max_steps", "--max-steps"),
                      ("lr", "--lr"), ("anchor_stride", "--anchor-stride"), ("regime", "--regime"),
                      ("eval_regimes", "--eval-regimes"), ("precision", "--precision"),
                      ("attn", "--attn"), ("device", "--device"), ("log_every", "--log-every"),
                      ("no_eval", "--no-eval")):
        _arg(cmd, flag, config.get(key))
    return "$PY " + " ".join(shlex.quote(x.replace("\\", "/")) for x in cmd[1:])


def _exact_command_override(run_dir: str) -> tuple[str, str] | None:
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    rel = "evidence/E1/calibration/cal01_q_provisional.json"
    cal = _json(os.path.join(repo, *rel.split("/")))
    if cal and _path(cal.get("run_dir", "")).lower() == _path(run_dir).lower():
        command = cal["command"]
        if command.startswith("python "):
            command = "$PY " + command[len("python "):]
        return command, f"recorded_in:{rel}"
    return None


def inventory_run(run_dir: str, campaign: str) -> dict:
    run_dir = _path(run_dir)
    config = _json(f"{run_dir}/config.json")
    timing = _json(f"{run_dir}/timing.json")
    start = _start_from_name(run_dir)
    exact = _exact_command_override(run_dir)
    if exact:
        command, command_source = exact
    elif config:
        command, command_source = reconstructed_command(config), "reconstructed_from_config.json"
    else:
        command, command_source = "not recorded; config.json unavailable", "unavailable"

    if timing:
        seconds = float(timing["total_seconds"])
        end = start + dt.timedelta(seconds=seconds) if start else None
        status = "completed"
        time_source = {"kind": "measured process total", "run": run_dir,
                       "artifact": f"{run_dir}/timing.json", "field": "total_seconds"}
    else:
        seconds, end = None, None
        status = "partial_artifacts"
        time_source = {"kind": "process duration not available", "run": run_dir, "artifact": None,
                       "note": "no timing.json; excluded from quantified observed time"}

    env = (config or {}).get("env", {})
    stable = hashlib.sha256(run_dir.lower().encode()).hexdigest()[:16]
    return {
        "id": f"e1-gpu-{stable}", "campaign": campaign, "run": os.path.basename(run_dir),
        "run_dir": run_dir, "status": status, "command": command, "command_source": command_source,
        "start_utc": _utc(start) if start else None, "end_utc": _utc(end) if end else None,
        "timestamp_source": "run directory suffix interpreted as Europe/Madrid; end=start+timing.total_seconds",
        "gpu": env.get("gpu") if config else None, "process_seconds": seconds,
        "train_seconds": float(timing["train_seconds"]) if timing and timing.get("train_seconds") is not None else None,
        "time_source": time_source,
        "peak_vram_alloc_mib": float(timing["vram_peak_alloc_mb"]) if timing and timing.get("vram_peak_alloc_mb") is not None else None,
        "peak_vram_reserved_mib": float(timing["vram_peak_reserved_mb"]) if timing and timing.get("vram_peak_reserved_mb") is not None else None,
        "arm": (config or {}).get("arm"), "label": (config or {}).get("label"),
        "seed": (config or {}).get("seed"),
        "steps": int(timing["steps"]) if timing and timing.get("steps") is not None else None,
        "accounting_scope": "this observed GPU process only; not a claim of complete cumulative quota",
    }


def _key(row: dict) -> str:
    return _path(str(row["run_dir"])).lower().rstrip("/") if row.get("run_dir") else "id:" + str(row.get("id"))


def upsert_rows(old: list[dict], new: list[dict]) -> list[dict]:
    """Preserve order/unknown fields; replace canonical fields for matching runs."""
    out = [dict(row) for row in old]
    positions = {_key(row): i for i, row in enumerate(out)}
    if len(positions) != len(out):
        raise ValueError("duplicate compute-log keys")
    for row in new:
        key = _key(row)
        if key in positions:
            out[positions[key]] = {**out[positions[key]], **row}
        else:
            positions[key] = len(out)
            out.append(dict(row))
    return out


def read_jsonl(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl_atomic(path: str, rows: list[dict]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="compute_log_", suffix=".jsonl", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", default=[], metavar="CAMPAIGN=PATH")
    ap.add_argument("--out", default="evidence/E1/compute_log.jsonl")
    args = ap.parse_args(argv)
    found = []
    for spec in args.root:
        if "=" not in spec:
            ap.error("--root must be CAMPAIGN=PATH")
        campaign, root = spec.split("=", 1)
        if not os.path.isdir(root):
            print(f"skip missing root: {root}")
            continue
        for name in sorted(os.listdir(root)):
            run_dir = os.path.join(root, name)
            if not os.path.isdir(run_dir):
                continue
            if not any(os.path.isfile(os.path.join(run_dir, f)) for f in ("config.json", "timing.json", "train_log.jsonl")):
                continue
            found.append(inventory_run(run_dir, campaign))
    rows = upsert_rows(read_jsonl(args.out), found)
    write_jsonl_atomic(args.out, rows)
    completed = [r for r in rows if r.get("status") == "completed" and r.get("process_seconds") is not None]
    observed = sum(r["process_seconds"] for r in completed)
    print(json.dumps({"rows": len(rows), "upserted": len(found), "completed_observed": len(completed),
                      "observed_completed_process_hours": observed / 3600,
                      "warning": "observed completed runs only; not an exact cumulative GPU quota"}))


if __name__ == "__main__":
    main()
