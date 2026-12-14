"""Generate and validate the machine-readable twin of R3's task tables."""
import argparse
import json
import os
from pathlib import Path
import re


def tasks(plan):
    result = []
    for line in plan.splitlines():
        if not line.startswith("| T-F"):
            continue
        key, title, raw, files, command, acceptance, budget, stops = (
            field.strip() for field in line.strip("|").split(" | ")
        )
        deps = []
        prefix = key[:5]
        for item in re.sub(r"\s*\([^)]*\)", "", raw).split(", "):
            if item == "—":
                continue
            if "–" in item:
                start, end = map(int, item.split("–"))
                deps.extend(f"{prefix}{i:02}" for i in range(start, end + 1))
            else:
                deps.append("T-" + item if item.startswith("F") else prefix + item)
        gates = sorted(set(re.findall(r"\bG-[A-Z][A-Z-]+\b", command)))
        result.append(dict(
            id=key, title=title, depends_on=deps, dependency_text=raw,
            cwd="$MD" if command.startswith("`cd \"$MD\"") else "$DWM",
            inputs=deps.copy(), outputs=files, required_gates=gates, command=command,
            acceptance=acceptance, budget=budget,
            requires_stop=list(dict.fromkeys(re.findall(r"STOP-(?:Ca|[ABC]|\d+)", stops))),
            stop_condition=stops, on_failure="BLOCKED · conservar evidencia, corregir y verificar de nuevo",
        ))
    seen = set()
    for task in result:
        if task["id"] in seen or not set(task["depends_on"]) <= seen:
            raise ValueError(f"invalid task or dependency: {task['id']} {task['depends_on']}")
        seen.add(task["id"])
    if not seen or result[-1]["id"] != "T-F6-07":
        raise ValueError("incomplete roadmap")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    reg = Path(os.environ["DWM_REG"]).resolve(strict=True)
    src = reg.parents[1] / "plan_sota_melee" / "10_ROADMAP_AGENTE.md"
    out = reg / "tasks.json"
    expected = tasks(src.read_text(encoding="utf8"))
    if args.write:
        content = json.dumps(expected, ensure_ascii=False, indent=2) + "\n"
        if not out.exists() or out.read_text(encoding="utf8") != content:
            out.write_text(content, encoding="utf8")
    if json.loads(out.read_text(encoding="utf8")) != expected:
        raise SystemExit("tasks.json differs from 10_ROADMAP_AGENTE.md")
    print(f"{len(expected)} tasks, dependency order verified")


if __name__ == "__main__":
    main()
