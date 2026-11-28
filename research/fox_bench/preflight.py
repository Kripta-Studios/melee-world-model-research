"""Freeze and verify provenance before a risk1 Fox mirror campaign."""

import argparse
import hashlib
import json
from pathlib import Path


EXPECTED = {
    "candidate": "faynt:10M-Arena,tactical=risk1/FOX",
    "opponent": "faynt:10M-Arena/FOX",
    "games": 48,
    "first_seed": 12000,
    "stages": ["BATTLEFIELD", "FINAL_DESTINATION"],
    "ucf": True,
    "temperature": 1.0,
    "lanes": 48,
    "workers": 1,
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_command(command):
    """Fail closed if the recorded argv does not implement the frozen protocol."""
    if len(command) < 4 or Path(command[1]).name != "run_faynt_tactical.py":
        raise ValueError("campaign must use the frozen tactical runner")
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("candidate")
    parser.add_argument("opponent")
    parser.add_argument("--games", required=True, type=int)
    parser.add_argument("--lanes", required=True, type=int)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--stages", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-ucf", action="store_true")
    try:
        parsed, unknown = parser.parse_known_args(command[2:])
    except SystemExit as error:
        raise ValueError("campaign command cannot be parsed") from error
    if unknown:
        raise ValueError(f"campaign command has unexpected arguments: {unknown}")
    actual = vars(parsed)
    frozen = {
        "candidate": EXPECTED["candidate"],
        "opponent": EXPECTED["opponent"],
        "games": EXPECTED["games"],
        "lanes": EXPECTED["lanes"],
        "workers": EXPECTED["workers"],
        "seed": EXPECTED["first_seed"],
        "stages": ",".join(EXPECTED["stages"]),
        "no_ucf": False,
    }
    for field, expected in frozen.items():
        if actual[field] != expected:
            raise ValueError(f"campaign differs at {field}: {actual[field]!r}, expected {expected!r}")
    if any("temperature=" in policy for policy in (actual["candidate"], actual["opponent"])):
        raise ValueError("temperature must remain Faynt's frozen default 1.0")


def build_manifest(repo, weights, command):
    repo, weights = Path(repo).resolve(), Path(weights).resolve()
    validate_command(command)
    lock_path = repo / "ops" / "route_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    locked = lock["weights"]["faynt"]["frisson-labs/Faynt-10M-Arena"]
    model = weights / "model.safetensors"
    measured = sha256(model)
    expected = locked["files"]["model.safetensors"]["sha256"]
    if measured != expected:
        raise ValueError(f"Faynt model differs from route lock: {measured} != {expected}")

    scripts = [
        repo / "ops" / "wsl" / "faynt_tactical_override.py",
        repo / "ops" / "wsl" / "run_faynt_tactical.py",
        repo / "research" / "fox_bench" / "score.py",
        repo / "research" / "fox_bench" / "preflight.py",
    ]
    return {
        "schema": "fox_risk1_preflight.v1",
        "protocol": EXPECTED,
        "command": command,
        "weights": {
            "identity": "frisson-labs/Faynt-10M-Arena",
            "revision": locked["revision"],
            "path": str(weights),
            "model_file": str(model),
            "model_sha256": measured,
            "route_lock_model_sha256": expected,
            "route_lock_match": True,
        },
        "files": {str(path.relative_to(repo)): sha256(path) for path in scripts},
        "route_lock": {"path": str(lock_path), "sha256": sha256(lock_path)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        raise ValueError("the exact campaign command is required after --")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite provenance: {args.out}")
    manifest = build_manifest(args.repo, args.weights, args.command)
    args.out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
