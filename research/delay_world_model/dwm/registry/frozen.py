"""Write-once, content-checked model manifests for each decision point."""
import argparse
import json
import os
from pathlib import Path
import re
from dwm.registry.records import append, file_sha, publication, utc
from dwm.registry.access import access_log, registry


def manifest_path(name):
    if not re.fullmatch(r"candidates_stopB|f3b_students|core_stop5|replicas_[A-Za-z0-9_-]+", name):
        raise ValueError(f"unregistered manifest {name}")
    root = registry() / "frozen"
    if root.is_symlink():
        raise ValueError("foreign frozen directory")
    return root / (name + ".sha256")


def checked_path(path):
    path = Path(path)
    if path.is_symlink() or any(c in str(path) for c in "\n\r\\") or not path.is_file():
        raise ValueError("invalid checkpoint or manifest input")
    real = path.resolve(strict=True)
    roots = (Path(os.environ[k]).resolve() for k in ("DWM_CKPT", "DWM_EXP", "DWM_REG", "MD"))
    if not any(real.is_relative_to(root) for root in roots) and not real.is_relative_to(
            (Path(os.environ["G"]) / "melee-llm/vendor/Faynt-Tournament/weights").resolve()):
        raise ValueError("model path outside registered roots")
    if (path.suffix.lower() not in {".json", ".pt", ".bin", ".safetensors", ".ckpt", ".onnx", ".py", ".pth"}
            or re.search(r"(^|[_.-])(user|credential[s]?|secret[s]?|token[s]?|auth|key[s]?)([_.-]|$)", path.name, re.I)):
        raise ValueError("not a model artifact")
    return real


def check_file(path, expected):
    if not re.fullmatch(r"[a-f0-9]{64}", expected) or file_sha(checked_path(path)) != expected:
        raise ValueError(f"checkpoint checksum mismatch for {Path(path).name}")


def model_files(path):
    path = Path(path)
    if path.is_dir() and not path.is_symlink():
        files = [checked_path(p) for p in path.rglob("*") if p.is_file() and p.suffix in
                 (".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".json", ".py", ".onnx")]
        if not any(p.suffix not in (".json", ".py") for p in files):
            raise ValueError("empty checkpoint directory")
        return sorted(files)
    return [checked_path(path)]


def declared_files(payload):
    if isinstance(payload, list):
        for item in payload:
            yield from declared_files(item)
    if isinstance(payload, dict):
        for key in ("path", "ckpt", "checkpoint", "weights", "config_path", "model_path"):
            value = payload.get(key)
            if isinstance(value, str) and value.startswith("/"):
                files = model_files(value)
                if len(files) == 1 and key != "config_path" and payload.get("sha256"):
                    check_file(files[0], payload["sha256"])
                yield from files
        for value in payload.values():
            yield from declared_files(value)


def write(name, sources=(), models_dir=None, pattern=None):
    target = manifest_path(name)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    files = set()
    for path in sources:
        source = checked_path(path)
        files.add(source)
        if source.suffix == ".json":
            files.update(declared_files(json.loads(source.read_text())))
    if models_dir:
        if not pattern or "/" in pattern or ".." in pattern:
            raise ValueError("require a simple model pattern")
        for match in Path(models_dir).rglob(pattern):
            files.update(model_files(match))
    if not any(p.suffix not in (".json", ".py") for p in files):
        raise ValueError("manifest must freeze actual model weights")
    payload = "".join(f"{file_sha(p)}  {p}\n" for p in sorted(files)).encode()
    publication(target, payload)
    append(access_log(), dict(event="freeze", manifest=name, utc=utc(), sha256=file_sha(target)))
    return target


def verify(name, *, record=True):
    path = manifest_path(name)
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"missing freeze {name}")
    from dwm.registry.records import records
    seals = [r for r in records(access_log()) if r.get("event") == "freeze" and r["manifest"] == name]
    if len(seals) != 1 or file_sha(path) != seals[0]["sha256"]:
        raise ValueError("altered or unregistered freeze")
    entries = {}
    for line in path.read_text().splitlines():
        expected, sep, artifact = line.partition("  ")
        if not sep or artifact in entries:
            raise ValueError("invalid or duplicate manifest row")
        check_file(artifact, expected)
        entries[artifact] = expected
    if not entries:
        raise ValueError("empty freeze")
    if record:
        append(access_log(), dict(event="verified", manifest=name, utc=utc(), sha256=file_sha(path)))
    return entries


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("check-file")
    check.add_argument("--path", required=True)
    check.add_argument("--sha256", required=True)
    sub.add_parser("verify").add_argument("--manifest", required=True)
    create = sub.add_parser("write")
    create.add_argument("--manifest", required=True)
    create.add_argument("--from", dest="sources")
    create.add_argument("--models-dir")
    create.add_argument("--pattern")
    args = parser.parse_args()
    if args.action == "check-file":
        check_file(args.path, args.sha256)
        print("verified", args.sha256)
    elif args.action == "write":
        print(write(args.manifest, args.sources.split(",") if args.sources else [],
                    args.models_dir, args.pattern))
    else:
        entries = verify(args.manifest)
        print("verified", args.manifest, len(entries), "artifacts")


if __name__ == "__main__":
    main()
