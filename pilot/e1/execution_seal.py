"""Snapshot reproducible y sello fail-closed para la campaña reducida E1.

No crea un sello por defecto: ``create-seal`` exige todos los campos de
autorización. Los snapshots contienen solo rutas enumeradas explícitamente.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import tarfile
from pathlib import Path, PurePosixPath

SNAPSHOT_SCHEMA = "E1-campaign-snapshot-v1"
SPEC_SCHEMA = "E1-campaign-snapshot-files-v1"
SEAL_SCHEMA = "E1-reduced-predictability-seal-v1"
TEXT_SUFFIXES = {".py", ".json", ".jsonl", ".md", ".txt", ".csv", ".toml", ".yaml", ".yml", ".sh"}
FORBIDDEN_PARTS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", "logs", "runs", "checkpoints"}
FORBIDDEN_SUFFIXES = {".log", ".pyc", ".pyo", ".pt", ".pth", ".ckpt"}


class SealError(ValueError):
    pass


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _relative_path(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise SealError(f"path must be a non-empty POSIX relative path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise SealError(f"unsafe snapshot path: {value}")
    lowered = {part.lower() for part in path.parts}
    if lowered & FORBIDDEN_PARTS or path.suffix.lower() in FORBIDDEN_SUFFIXES:
        raise SealError(f"private/generated artifact forbidden: {value}")
    return path


def _payload(path: Path, logical: PurePosixPath) -> bytes:
    data = path.read_bytes()
    if logical.suffix.lower() in TEXT_SUFFIXES or logical.name == ".gitattributes":
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SealError(f"declared text is not UTF-8: {logical}") from exc
        data = text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    return data


def _tar_info(name: str, size: int, mode: int = 0o644) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size, info.mode = size, mode
    info.uid = info.gid = info.mtime = 0
    info.uname = info.gname = ""
    return info


def load_spec(spec_path: Path) -> list[PurePosixPath]:
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SealError(f"cannot read snapshot spec: {spec_path}") from exc
    if spec.get("schema") != SPEC_SCHEMA or not isinstance(spec.get("files"), list):
        raise SealError(f"snapshot spec must use {SPEC_SCHEMA} and a files list")
    paths = [_relative_path(value) for value in spec["files"]]
    names = [str(path) for path in paths]
    if len(names) != len(set(names)):
        raise SealError("duplicate path in snapshot spec")
    return sorted(paths, key=str)


def build_snapshot(repo, spec_path, out_dir) -> dict:
    repo, spec_path, out_dir = Path(repo).resolve(), Path(spec_path).resolve(), Path(out_dir).resolve()
    entries = []
    payloads = {}
    for logical in load_spec(spec_path):
        source = (repo / Path(*logical.parts)).resolve()
        try:
            source.relative_to(repo)
        except ValueError as exc:
            raise SealError(f"snapshot path escapes repository: {logical}") from exc
        if not source.is_file() or source.is_symlink():
            raise SealError(f"required regular file missing: {logical}")
        data = _payload(source, logical)
        # El checkout de Windows no conserva de forma fiable el bit ejecutable.
        # Todos los artefactos se invocan mediante su intérprete, así que se fija 0644.
        mode = "0644"
        payloads[str(logical)] = data
        entries.append({"path": str(logical), "sha256": _sha(data), "bytes": len(data), "mode": mode})
    manifest = {"schema": SNAPSHOT_SCHEMA, "format": "tar-posix-lf-v1", "files": entries}
    manifest_bytes = _canonical_json(manifest)
    payloads["SNAPSHOT_MANIFEST.json"] = manifest_bytes
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / "campaign_snapshot.tar"
    with tarfile.open(archive, "w", format=tarfile.PAX_FORMAT) as tf:
        for name in sorted(payloads):
            mode = 0o644
            if name != "SNAPSHOT_MANIFEST.json":
                mode = int(next(x["mode"] for x in entries if x["path"] == name), 8)
            data = payloads[name]
            tf.addfile(_tar_info(name, len(data), mode), io.BytesIO(data))
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_bytes(manifest_bytes)
    verify_snapshot(archive, manifest_path)
    return {"manifest": str(manifest_path), "snapshot": str(archive),
            "manifest_sha256": _sha(manifest_bytes), "snapshot_sha256": _read_sha(archive),
            "files": len(entries)}


def verify_snapshot(archive, manifest_path) -> dict:
    archive, manifest_path = Path(archive), Path(manifest_path)
    manifest_bytes = manifest_path.read_bytes()
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SealError("invalid snapshot manifest") from exc
    if manifest.get("schema") != SNAPSHOT_SCHEMA or _canonical_json(manifest) != manifest_bytes:
        raise SealError("manifest is not canonical or has unsupported schema")
    expected = {row["path"]: row for row in manifest.get("files", [])}
    if len(expected) != len(manifest.get("files", [])):
        raise SealError("duplicate manifest path")
    for name in expected:
        _relative_path(name)
    with tarfile.open(archive, "r:") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        if names != sorted(names) or set(names) != set(expected) | {"SNAPSHOT_MANIFEST.json"}:
            raise SealError("snapshot member set/order mismatch")
        for member in members:
            if not member.isfile() or (member.uid, member.gid, member.mtime, member.uname, member.gname) != (0, 0, 0, "", ""):
                raise SealError(f"non-portable tar metadata: {member.name}")
            data = tf.extractfile(member).read()
            if member.name == "SNAPSHOT_MANIFEST.json":
                if data != manifest_bytes:
                    raise SealError("embedded manifest mismatch")
            else:
                row = expected[member.name]
                if len(data) != row["bytes"] or _sha(data) != row["sha256"]:
                    raise SealError(f"snapshot hash mismatch: {member.name}")
                if member.mode != int(row["mode"], 8):
                    raise SealError(f"snapshot mode mismatch: {member.name}")
    return {"files": len(expected), "manifest_sha256": _sha(manifest_bytes),
            "snapshot_sha256": _read_sha(archive)}


def create_seal(manifest_path, archive, output, *, git_commit: str, sealed_utc: str,
                authorized_by: str, cpu_validation: dict, bindings: dict,
                authorized_execution_profiles: list[str], authorized_phases: list[str]) -> dict:
    manifest_path, archive, output = Path(manifest_path), Path(archive), Path(output)
    verified = verify_snapshot(archive, manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not re.fullmatch(r"[0-9a-f]{40}", git_commit):
        raise SealError("git_commit must be 40 lowercase hexadecimal characters")
    if not authorized_by or not sealed_utc or cpu_validation.get("status") != "passed":
        raise SealError("authorization, UTC timestamp and passing CPU validation are required")
    files = {row["path"]: row["sha256"] for row in manifest["files"]}
    required_bindings = {"contract", "plan", "calibration", "runner"}
    if not isinstance(bindings, dict) or set(bindings) != required_bindings:
        raise SealError(f"bindings must be exactly {sorted(required_bindings)}")
    if any(path not in files for path in bindings.values()):
        raise SealError("every bound runtime input must be present in snapshot files")
    if (not isinstance(authorized_execution_profiles, list) or not authorized_execution_profiles
            or any(not isinstance(x, str) or not x for x in authorized_execution_profiles)):
        raise SealError("at least one authorized execution profile is required")
    if (not isinstance(authorized_phases, list) or not authorized_phases
            or any(not isinstance(x, str) or not x for x in authorized_phases)):
        raise SealError("at least one authorized phase is required")
    seal = {"schema": SEAL_SCHEMA, "status": "SEALED", "git_commit": git_commit,
            "code_sha256": verified["snapshot_sha256"], "sealed_utc": sealed_utc, "authorized_by": authorized_by,
            "cpu_validation": cpu_validation,
            "authorized_execution_profiles": sorted(set(authorized_execution_profiles)),
            "authorized_phases": sorted(set(authorized_phases)),
            "bindings": bindings, "files": files,
            "snapshot": {"path": "campaign_snapshot.tar", "sha256": verified["snapshot_sha256"],
                         "manifest_path": "manifest.json", "manifest_sha256": verified["manifest_sha256"]}}
    output.write_bytes(_canonical_json(seal))
    return seal


def verify_seal(seal_path, root, manifest_path=None, archive=None, *, required_bindings=None,
                execution_profile=None, phase=None) -> dict:
    seal_path, root = Path(seal_path), Path(root).resolve()
    try:
        seal_bytes = seal_path.read_bytes()
        seal = json.loads(seal_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SealError("invalid or missing seal") from exc
    required = {"schema", "status", "git_commit", "code_sha256", "sealed_utc", "authorized_by",
                "cpu_validation", "authorized_execution_profiles", "authorized_phases", "bindings", "files", "snapshot"}
    if seal.get("schema") != SEAL_SCHEMA or seal.get("status") != "SEALED" or not required <= set(seal):
        raise SealError("seal schema/status/fields invalid")
    if _canonical_json(seal) != seal_bytes or seal.get("cpu_validation", {}).get("status") != "passed":
        raise SealError("seal is not canonical or CPU validation did not pass")
    files = seal.get("files")
    if not isinstance(files, dict) or not files:
        raise SealError("seal files mapping is empty")
    bindings = seal.get("bindings")
    if (not isinstance(bindings, dict) or set(bindings) != {"contract", "plan", "calibration", "runner"}
            or any(path not in files for path in bindings.values())):
        raise SealError("seal runtime bindings are invalid")
    if required_bindings is not None and bindings != required_bindings:
        raise SealError("runtime bindings differ from seal")
    profiles = seal.get("authorized_execution_profiles")
    if not isinstance(profiles, list) or not profiles:
        raise SealError("seal has no authorized execution profile")
    if execution_profile is not None and execution_profile not in profiles:
        raise SealError("execution profile is not authorized by seal")
    phases = seal.get("authorized_phases")
    if not isinstance(phases, list) or not phases:
        raise SealError("seal has no authorized phase")
    if phase is not None and phase not in phases:
        raise SealError("execution phase is not authorized by seal")
    if seal.get("code_sha256") != seal.get("snapshot", {}).get("sha256"):
        raise SealError("code_sha256 differs from sealed snapshot identity")
    for name, digest in files.items():
        logical = _relative_path(name)
        target = (root / Path(*logical.parts)).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise SealError(f"sealed path escapes root: {name}") from exc
        if not target.is_file() or _sha(_payload(target, logical)) != digest:
            raise SealError(f"hash mismatch or missing sealed file: {name}")
    if manifest_path is not None or archive is not None:
        if manifest_path is None or archive is None:
            raise SealError("manifest and archive must be supplied together")
        verified = verify_snapshot(archive, manifest_path)
        snap = seal["snapshot"]
        if verified["manifest_sha256"] != snap.get("manifest_sha256") or verified["snapshot_sha256"] != snap.get("sha256"):
            raise SealError("sealed snapshot hash mismatch")
        if seal.get("code_sha256") != verified["snapshot_sha256"]:
            raise SealError("code_sha256 differs from sealed snapshot")
    return seal


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build-snapshot")
    build.add_argument("--repo", default="."); build.add_argument("--spec", required=True); build.add_argument("--out-dir", required=True)
    check = sub.add_parser("verify-snapshot")
    check.add_argument("--archive", required=True); check.add_argument("--manifest", required=True)
    seal = sub.add_parser("create-seal")
    seal.add_argument("--manifest", required=True); seal.add_argument("--archive", required=True); seal.add_argument("--out", required=True)
    seal.add_argument("--git-commit", required=True)
    seal.add_argument("--sealed-utc", required=True); seal.add_argument("--authorized-by", required=True)
    seal.add_argument("--cpu-validation", required=True, help="JSON con status=passed y comando")
    seal.add_argument("--bind", action="append", required=True, help="contract=PATH, plan=PATH, calibration=PATH, runner=PATH")
    seal.add_argument("--authorize-profile", action="append", required=True)
    seal.add_argument("--authorize-phase", action="append", required=True)
    verify = sub.add_parser("verify-seal")
    verify.add_argument("--seal", required=True); verify.add_argument("--root", required=True)
    verify.add_argument("--manifest"); verify.add_argument("--archive")
    verify.add_argument("--execution-profile")
    verify.add_argument("--phase")
    args = ap.parse_args(argv)
    if args.command == "build-snapshot":
        result = build_snapshot(args.repo, args.spec, args.out_dir)
    elif args.command == "verify-snapshot":
        result = verify_snapshot(args.archive, args.manifest)
    elif args.command == "create-seal":
        bindings = dict(value.split("=", 1) for value in args.bind)
        result = create_seal(args.manifest, args.archive, args.out, git_commit=args.git_commit,
                             sealed_utc=args.sealed_utc, authorized_by=args.authorized_by,
                             cpu_validation=json.loads(args.cpu_validation), bindings=bindings,
                             authorized_execution_profiles=args.authorize_profile,
                             authorized_phases=args.authorize_phase)
    else:
        result = verify_seal(args.seal, args.root, args.manifest, args.archive,
                             execution_profile=args.execution_profile, phase=args.phase)
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
