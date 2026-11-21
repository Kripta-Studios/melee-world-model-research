"""Read-only audit of the completed E0 timing campaign on the Windows PC.

This script does not run benchmarks or modify the input JSONL files.  It emits a
JSON summary to stdout.  Quantiles use linear interpolation at (n - 1) * q,
which is the method used by the p99 values stored in present_raw.jsonl.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median
from typing import Any, Iterable


HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    invalid = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                invalid += 1
    return rows, invalid


def quantile(values: Iterable[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    rank = (len(ordered) - 1) * q
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return float(ordered[low])
    return float(ordered[low] + (rank - low) * (ordered[high] - ordered[low]))


def rounded(value: float) -> float | None:
    return None if math.isnan(value) else round(value, 3)


def command_summary(path: Path) -> dict[str, Any]:
    lines = path.read_text(encoding="utf-8").splitlines()
    starts = [line for line in lines if " START " in line]
    ends = [line for line in lines if " END " in line]
    return {
        "lines": len(lines),
        "starts": len(starts),
        "ends": len(ends),
        "return_codes": dict(sorted(collections.Counter(
            int(match.group(1))
            for line in ends
            if (match := re.search(r"\brc=(\d+)", line))
        ).items())),
        "starts_by_program": {
            "fake_runner.py": sum("fake_runner.py" in line for line in starts),
            "bench_present.py": sum("bench_present.py" in line for line in starts),
        },
        "campaign_done": any("CAMPAIGN DONE" in line for line in lines),
    }


def wrapper_summary(rows: list[dict[str, Any]], invalid: int) -> dict[str, Any]:
    run_rows = [row for row in rows if row.get("kind") == "run"]
    decisions: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        if row.get("kind") == "decision":
            decisions[row["label"]].append(row)

    per_run: list[dict[str, Any]] = []
    for label, group in decisions.items():
        fallbacks = collections.Counter(row["fallback_used"] for row in group)
        compute = [row["compute_ms"] for row in group if row.get("compute_ms") is not None]
        overhead = [row["wrapper_overhead_ms"] for row in group
                    if row.get("wrapper_overhead_ms") is not None]
        per_run.append({
            "label": label,
            "agent": label.split("|", 1)[0],
            "mode": group[0]["mode"],
            "rep": int(label.rsplit("rep", 1)[1]),
            "decisions": len(group),
            "latency_p99_ms": quantile((row["latency_ms"] for row in group), 0.99),
            "compute_p99_ms": quantile(compute, 0.99),
            "overhead_p99_ms": quantile(overhead, 0.99),
            "deadline_misses": sum(bool(row["deadline_missed"]) for row in group),
            "accepted_after_deadline": sum(bool(row["accepted_after_deadline"]) for row in group),
            "agent_errors": sum("agent_error" in row for row in group),
            "fallbacks": dict(fallbacks),
            "send_null": sum(row.get("send_ts_ns") is None for row in group),
        })

    aggregates: list[dict[str, Any]] = []
    aggregate_groups: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for row in per_run:
        aggregate_groups[(row["agent"], row["mode"])].append(row)
    for (agent, mode), group in sorted(aggregate_groups.items()):
        decisions_count = sum(row["decisions"] for row in group)
        misses = sum(row["deadline_misses"] for row in group)
        fallback_totals: collections.Counter[str] = collections.Counter()
        for row in group:
            fallback_totals.update(row["fallbacks"])
        latency_p99 = [row["latency_p99_ms"] for row in group]
        compute_p99 = [row["compute_p99_ms"] for row in group]
        aggregates.append({
            "agent": agent,
            "mode": mode,
            "repetitions": len(group),
            "decisions": decisions_count,
            "latency_p99_ms_min_median_max": [rounded(min(latency_p99)),
                                               rounded(median(latency_p99)),
                                               rounded(max(latency_p99))],
            "compute_p99_ms_min_median_max": [rounded(min(compute_p99)),
                                               rounded(median(compute_p99)),
                                               rounded(max(compute_p99))],
            "fits_10ms_p99_all_reps": max(latency_p99) <= 10.0,
            "deadline_misses": misses,
            "deadline_miss_pct": round(100 * misses / decisions_count, 3),
            "fallbacks": dict(fallback_totals),
            "agent_errors": sum(row["agent_errors"] for row in group),
        })

    return {
        "rows": len(rows),
        "invalid_json_lines": invalid,
        "run_records": len(run_rows),
        "decision_records": sum(len(group) for group in decisions.values()),
        "unique_labels": len(decisions),
        "all_runs_have_1800_decisions": all(len(group) == 1800 for group in decisions.values()),
        "aggregates": aggregates,
        "boundary_send_null": sum(row.get("send_ts_ns") is None
                                  for group in decisions.values() for row in group),
    }


def config_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (row["core"], row["impl"], row["mode"], row["device"],
            row["threads"], row["D"], row["q"])


def present_summary(rows: list[dict[str, Any]], invalid: int) -> dict[str, Any]:
    kinds = collections.Counter(row.get("kind") for row in rows)
    present = [row for row in rows if row.get("kind") == "present"]
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
    for row in present:
        groups[config_key(row)].append(row)

    configs: list[dict[str, Any]] = []
    for key, group in groups.items():
        p99 = [float(row["p99_ms"]) for row in group]
        worst, best = max(p99), min(p99)
        verdict = "SI" if worst <= 10 else "NO" if best > 10 else "LIMITE"
        configs.append({
            "core": key[0], "impl": key[1], "mode": key[2], "device": key[3],
            "threads": key[4], "D": key[5], "q": key[6],
            "repetitions": len(group),
            "p99_ms_min_median_max": [rounded(best), rounded(median(p99)), rounded(worst)],
            "verdict_10ms": verdict,
        })

    family_groups: dict[tuple[str, str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for config in configs:
        family_groups[(config["device"], config["mode"], config["D"])].append(config)
    families: list[dict[str, Any]] = []
    for (device, mode, delay), group in sorted(family_groups.items()):
        verdicts = collections.Counter(row["verdict_10ms"] for row in group)
        best = min(group, key=lambda row: row["p99_ms_min_median_max"][2])
        families.append({
            "device": device,
            "mode": mode,
            "D": delay,
            "configurations": len(group),
            "verdict_counts": {name: verdicts.get(name, 0) for name in ("SI", "LIMITE", "NO")},
            "best_configuration": {
                "core": best["core"], "impl": best["impl"], "threads": best["threads"],
                "q": best["q"], "repetitions": best["repetitions"],
                "p99_ms_min_median_max": best["p99_ms_min_median_max"],
            },
        })

    repetitions = sorted({int(row["rep"]) for row in present})
    expected_pairs = {(key, rep) for key in groups for rep in repetitions}
    observed_pairs = {(config_key(row), int(row["rep"])) for row in present}
    missing = sorted(expected_pairs - observed_pairs, key=str)
    partial = [{name: row[name] for name in
                ("device", "mode", "threads", "core", "impl", "rep", "D", "q", "n", "p99_ms")}
               for row in present if int(row["n"]) < 150]

    # Independently verify every stored p99 from raw_total_ms.
    p99_max_abs_error = max(abs(quantile(row["raw_total_ms"], 0.99) - row["p99_ms"])
                            for row in present)
    end_rows = [row for row in rows if row.get("kind") == "end"]
    return {
        "rows": len(rows),
        "invalid_json_lines": invalid,
        "kinds": dict(kinds),
        "samples_total": sum(int(row["n"]) for row in present),
        "repetitions": {str(rep): sum(int(row["rep"]) == rep for row in present)
                        for rep in repetitions},
        "unique_configurations": len(groups),
        "expected_present_records": len(expected_pairs),
        "observed_present_records": len(observed_pairs),
        "missing_configuration_repetitions": len(missing),
        "configurations_with_2_repetitions": sum(row["repetitions"] == 2 for row in configs),
        "partial_records_n_lt_150": partial,
        "truncated_end_records": sum(bool(row.get("truncated")) for row in end_rows),
        "stored_p99_max_abs_error_ms": p99_max_abs_error,
        "families": families,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commands", type=Path, default=HERE / "commands.log")
    parser.add_argument("--stderr", type=Path, default=HERE / "stderr.log")
    parser.add_argument("--present", type=Path, default=HERE / "present_raw.jsonl")
    parser.add_argument("--wrapper", type=Path, required=True,
                        help="external raw wrapper.jsonl (kept outside the repository)")
    args = parser.parse_args()

    present_rows, present_invalid = read_jsonl(args.present)
    wrapper_rows, wrapper_invalid = read_jsonl(args.wrapper)
    inputs = {
        "commands_log": args.commands,
        "stderr_log": args.stderr,
        "present_raw": args.present,
        "wrapper_raw_external": args.wrapper,
    }
    result = {
        "method": "linear quantile at (n-1)*q; config verdict SI iff worst rep <=10 ms, "
                  "NO iff best rep >10 ms, else LIMITE",
        "inputs": {name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
                   for name, path in inputs.items()},
        "commands": command_summary(args.commands),
        "stderr_bytes": args.stderr.stat().st_size,
        "wrapper": wrapper_summary(wrapper_rows, wrapper_invalid),
        "present": present_summary(present_rows, present_invalid),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
