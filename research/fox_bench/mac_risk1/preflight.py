"""Freeze the independent Mac risk1 cohort before launching it."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path


EXPECTED_MODEL_SHA256 = "d3a841e6f18eb86ed86d1e94ad0ffc8decebf8dfbb26cc5e670c0fd68a5409b2"
PROTOCOL = {
    "candidate": "faynt:10M-Arena,tactical=risk1/FOX",
    "opponent": "faynt:10M-Arena/FOX",
    "games": 48,
    "lanes": 48,
    "workers": 1,
    "first_seed": 14000,
    "stages": "BATTLEFIELD,FINAL_DESTINATION",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def validate(command):
    if len(command) < 3 or Path(command[1]).name != "run_faynt_tactical.py":
        raise ValueError("command must use run_faynt_tactical.py")
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("candidate")
    parser.add_argument("opponent")
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--lanes", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stages", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-graph", action="store_true")
    parsed, unknown = parser.parse_known_args(command[2:])
    if unknown:
        raise ValueError(f"unexpected arguments: {unknown}")
    expected = {**PROTOCOL, "seed": PROTOCOL["first_seed"], "no_graph": True}
    for field in ("candidate", "opponent", "games", "lanes", "workers", "seed", "stages", "no_graph"):
        if getattr(parsed, field) != expected[field]:
            raise ValueError(f"protocol mismatch at {field}: {getattr(parsed, field)!r} != {expected[field]!r}")
    if any("temperature=" in policy or "delay=" in policy or "own=" in policy
           for policy in (parsed.candidate, parsed.opponent)):
        raise ValueError("temperature/delay/own must remain at frozen defaults")
    return vars(parsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--selector", required=True, type=Path)
    parser.add_argument("--backend", required=True, type=Path)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--score", required=True, type=Path)
    parser.add_argument("--melee-llm", required=True, type=Path)
    parser.add_argument("--melee-brute", required=True, type=Path)
    parser.add_argument("--slippi-ai", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    parsed = validate(command)
    model = args.weights / "model.safetensors"
    model_hash = sha256(model)
    if model_hash != EXPECTED_MODEL_SHA256:
        raise ValueError(f"unexpected model hash: {model_hash}")
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    payload = {
        "schema": "fox_risk1_mac_preflight.v1",
        "protocol": PROTOCOL,
        "parsed_argv": parsed,
        "argv": command,
        "environment": {
            "FARM_FAYNT_DEVICE": "cpu", "FARM_FAYNT_THREADS": "6",
            "PYTHONPATH": ".", "graph": False, "ucf": True,
            "host": platform.node(), "platform": platform.platform(),
        },
        "weights": {"path": str(args.weights), "model_sha256": model_hash},
        "revisions": {
            "melee_llm": git_revision(args.melee_llm),
            "melee_brute": git_revision(args.melee_brute),
            "slippi_ai": git_revision(args.slippi_ai),
        },
        "files": {name: {"path": str(path), "sha256": sha256(path)} for name, path in {
            "selector": args.selector, "backend": args.backend, "runner": args.runner, "score": args.score,
            "preflight": Path(__file__),
        }.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
