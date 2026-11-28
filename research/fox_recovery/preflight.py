"""Freeze and verify provenance before the recovery-v2 head-to-head."""
import argparse
import hashlib
import json
from pathlib import Path

EXPECTED = {
    "candidate": "faynt:10M-Arena,tactical=recovery/FOX",
    "opponent": "faynt:10M-Arena/FOX",
    "games": 48,
    "seed": 13000,
    "lanes": 48,
    "workers": 1,
    "stages": "BATTLEFIELD,FINAL_DESTINATION",
}

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

def validate_command(command):
    if len(command) < 4 or Path(command[1]).name != "run_faynt_recovery.py":
        raise ValueError("campaign must use the isolated recovery runner")
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("candidate")
    parser.add_argument("opponent")
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--lanes", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stages", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-ucf", action="store_true")
    parser.add_argument("--no-graph", action="store_true")
    try:
        parsed, unknown = parser.parse_known_args(command[2:])
    except SystemExit as error:
        raise ValueError("campaign command cannot be parsed") from error
    if unknown:
        raise ValueError(f"unexpected campaign arguments: {unknown}")
    for field, expected in EXPECTED.items():
        if getattr(parsed, field) != expected:
            raise ValueError(f"{field}: {getattr(parsed, field)!r} != {expected!r}")
    if parsed.no_ucf:
        raise ValueError("UCF must remain enabled")
    if not parsed.no_graph:
        raise ValueError("Mac CPU campaign must disable CUDA graph capture")
    if any("temperature=" in policy for policy in (parsed.candidate, parsed.opponent)):
        raise ValueError("temperature must remain Faynt's default 1.0")

def build_manifest(repo, weights, command):
    repo, weights = Path(repo).resolve(), Path(weights).resolve()
    validate_command(command)
    lock_path = repo / "ops" / "route_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    locked = lock["weights"]["faynt"]["frisson-labs/Faynt-10M-Arena"]
    model_path = weights / "model.safetensors"
    measured = sha256(model_path)
    expected = locked["files"]["model.safetensors"]["sha256"]
    if measured != expected:
        raise ValueError(f"Faynt model hash mismatch: {measured} != {expected}")
    files = [
        "ops/wsl/faynt_recovery_override.py",
        "ops/wsl/run_faynt_recovery.py",
        "research/fox_recovery/model.py",
        "research/fox_recovery/selector.py",
        "research/fox_recovery/weights_v2.npz",
        "research/fox_bench/score.py",
        "research/fox_recovery/preflight.py",
    ]
    return {
        "schema": "fox_recovery_head_to_head_preflight.v1",
        "protocol": EXPECTED,
        "command": command,
        "weights": {"identity": "frisson-labs/Faynt-10M-Arena", "revision": locked["revision"],
                    "model_sha256": measured, "route_lock_match": True},
        "files": {path: sha256(repo / path) for path in files},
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
        raise ValueError("the exact campaign command is required")
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite provenance: {args.out}")
    manifest = build_manifest(args.repo, args.weights, args.command)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
