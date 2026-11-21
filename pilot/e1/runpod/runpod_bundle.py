"""Guards offline para el staging RunPod de E1; nunca crea Pods ni ejecuta GPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone


class GuardError(ValueError):
    pass


HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
PROHIBITED = ("independent_test", "holdout", "private")
EXECUTION_PROFILE = "runpod-linux-e1-v1"
SEALED_TEXT_SUFFIXES = {".py", ".json", ".jsonl", ".md", ".txt", ".csv",
                        ".toml", ".yaml", ".yml", ".sh"}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_sealed_file(path: str, logical_path: str) -> str:
    suffix = os.path.splitext(logical_path)[1].lower()
    if suffix not in SEALED_TEXT_SUFFIXES and os.path.basename(logical_path) != ".gitattributes":
        return sha256_file(path)
    try:
        with open(path, "rb") as fh:
            text = fh.read().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GuardError(f"sealed text is not UTF-8: {logical_path}") from exc
    canonical = text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def read_json(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _safe_rel(path: str) -> str:
    normalized = path.replace("\\", "/")
    low = normalized.lower()
    if os.path.isabs(path) or normalized.startswith("../") or "/../" in normalized:
        raise GuardError(f"unsafe relative path: {path}")
    if any(token in low for token in PROHIBITED):
        raise GuardError(f"prohibited path: {path}")
    return normalized


def _require_hash(actual: str, expected: str, label: str) -> None:
    if not HEX64.fullmatch(str(expected)) or actual != expected:
        raise GuardError(f"hash mismatch for {label}: {actual} != {expected}")


def validate_payload(cache_dir: str, projectiles: str, contract_path: str) -> dict:
    contract = read_json(contract_path)
    if contract.get("schema") != "E1-reduced-predictability-contract-v1":
        raise GuardError("wrong reduced campaign contract schema")
    data = contract.get("data", {})
    index_path = os.path.join(cache_dir, "index.json")
    vocab_path = os.path.join(cache_dir, "vocab.json")
    for path in (index_path, vocab_path, projectiles):
        if not os.path.isfile(path):
            raise GuardError(f"missing payload file: {path}")
    _require_hash(sha256_file(index_path), data.get("index_sha256"), "cache index")
    _require_hash(sha256_file(vocab_path), data.get("vocab_sha256"), "cache vocab")
    projectile_spec = data.get("projectiles", {})
    _require_hash(sha256_file(projectiles), projectile_spec.get("sha256"), "projectile sidecar")

    index = read_json(index_path)
    counts = Counter(row.get("split") for row in index.get("games", []))
    unknown = set(counts) - {"train", "val", "test"}
    if unknown:
        raise GuardError(f"unknown cache splits: {sorted(unknown)}")
    got_counts = {name: int(counts.get(name, 0)) for name in ("train", "val", "test")}
    expected_counts = {"train": int(data.get("train_games", -1)), "val": int(data.get("val_games", -1)),
                       "test": int(data.get("test_games", -1))}
    if got_counts != expected_counts or got_counts["test"] != 0:
        raise GuardError(f"test forbidden or split counts mismatch: {got_counts} != {expected_counts}")

    import numpy as np
    arr = np.load(projectiles, mmap_mode="r", allow_pickle=False)
    expected_shape = tuple(map(int, projectile_spec.get("shape", [])))
    if tuple(arr.shape) != expected_shape:
        raise GuardError(f"projectile shape mismatch: {tuple(arr.shape)} != {expected_shape}")
    return {"index_sha256": data["index_sha256"], "vocab_sha256": data["vocab_sha256"],
            "sidecar_sha256": projectile_spec["sha256"], "projectiles_shape": list(arr.shape),
            "split_counts": got_counts, "contains_test": False}


def verify_campaign_seal(repo: str, seal_path: str) -> dict:
    if not os.path.isfile(seal_path):
        raise GuardError(f"campaign seal missing: {seal_path}")
    seal = read_json(seal_path)
    if seal.get("schema") != "E1-reduced-predictability-seal-v1" or seal.get("status") != "SEALED":
        raise GuardError("campaign seal must have the exact schema and status SEALED")
    if not HEX40.fullmatch(str(seal.get("git_commit", ""))):
        raise GuardError("campaign seal git_commit is invalid")
    if not HEX64.fullmatch(str(seal.get("code_sha256", ""))):
        raise GuardError("campaign seal code_sha256 is invalid")
    if not seal.get("authorized_by") or not seal.get("sealed_utc"):
        raise GuardError("campaign seal lacks authorization metadata")
    profiles = seal.get("authorized_execution_profiles")
    if not isinstance(profiles, list) or EXECUTION_PROFILE not in profiles:
        raise GuardError(f"campaign seal does not authorize execution profile {EXECUTION_PROFILE}")
    cpu = seal.get("cpu_validation")
    if not isinstance(cpu, dict) or str(cpu.get("status", "")).upper() not in ("PASS", "PASSED"):
        raise GuardError("campaign seal lacks passing CPU validation")
    files = seal.get("files")
    if not isinstance(files, dict) or not files:
        raise GuardError("campaign seal files must be a non-empty mapping")
    for rel, expected in files.items():
        rel = _safe_rel(rel)
        path = os.path.join(repo, *rel.split("/"))
        if not os.path.isfile(path):
            raise GuardError(f"sealed file missing: {rel}")
        _require_hash(sha256_sealed_file(path, rel), expected, rel)
    git_dir = os.path.join(repo, ".git")
    if os.path.exists(git_dir):
        head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], check=True,
                              text=True, capture_output=True).stdout.strip()
        if head != seal["git_commit"]:
            raise GuardError(f"git commit mismatch: {head} != {seal['git_commit']}")
    return seal


def verify_bundle_manifest(path: str, base_dir: str) -> dict:
    manifest = read_json(path)
    if manifest.get("schema") != "E1-runpod-bundle-v1" or manifest.get("contains_test") is True:
        raise GuardError("bundle manifest schema/contains_test invalid")
    files = manifest.get("files")
    if files is None and "archives" in manifest:
        if manifest.get("split_whitelist") != ["train", "val"]:
            raise GuardError("bundle split whitelist must be exactly train,val")
        files = [{"path": row.get("name"), "size": row.get("size_bytes"),
                  "sha256": row.get("sha256"), "split": "train,val"}
                 for row in manifest["archives"]]
        for archive in manifest["archives"]:
            is_data = "data" in str(archive.get("name", "")).lower()
            for member in archive.get("members", []):
                rel = _safe_rel(member.get("path", ""))
                if is_data and any(part.lower() in ("test", "tests") for part in rel.split("/")):
                    raise GuardError(f"prohibited test payload member: {rel}")
    if not isinstance(files, list) or not files:
        raise GuardError("bundle manifest has no files")
    for row in files:
        rel = _safe_rel(row.get("path", ""))
        if row.get("split") == "test":
            raise GuardError(f"prohibited test split: {rel}")
        target = os.path.join(base_dir, *rel.split("/"))
        if not os.path.isfile(target):
            raise GuardError(f"bundle file missing: {rel}")
        if os.path.getsize(target) != int(row.get("size", -1)):
            raise GuardError(f"size mismatch for {rel}")
        _require_hash(sha256_file(target), row.get("sha256"), rel)
    return {"n_files": len(files), "contains_test": False,
            "manifest_sha256": sha256_file(path)}


def verify_preflight_receipt(path: str, max_age_seconds: int = 3600) -> dict:
    if not os.path.isfile(path):
        raise GuardError(f"preflight receipt missing: {path}")
    receipt = read_json(path)
    if receipt.get("schema") != "E1-runpod-preflight-v1" or receipt.get("status") != "PASS":
        raise GuardError("preflight receipt is not PASS")
    if receipt.get("execution_profile") != EXECUTION_PROFILE:
        raise GuardError(f"preflight receipt profile is not {EXECUTION_PROFILE}")
    try:
        generated = datetime.fromisoformat(str(receipt["generated_utc"]).replace("Z", "+00:00"))
    except (KeyError, ValueError) as exc:
        raise GuardError("preflight receipt timestamp is invalid") from exc
    age = (datetime.now(timezone.utc) - generated.astimezone(timezone.utc)).total_seconds()
    if age < -300 or age > max_age_seconds:
        raise GuardError(f"preflight receipt is stale: age={age:.0f}s")
    checks = receipt.get("checks")
    if not isinstance(checks, dict) or not checks or not all(value is True for value in checks.values()):
        raise GuardError("preflight receipt contains failed checks")
    return receipt


def create_preflight_receipt(path: str, metadata: dict, checks: dict) -> dict:
    if not checks or not all(value is True for value in checks.values()):
        raise GuardError("cannot create PASS receipt with failed checks")
    receipt = {"schema": "E1-runpod-preflight-v1", "status": "PASS",
               "execution_profile": EXECUTION_PROFILE,
               "generated_utc": datetime.now(timezone.utc).isoformat(),
               "checks": checks, **metadata}
    _write_json(path, receipt)
    return receipt


def verify_extracted(manifest_path: str, archive_name: str, root: str) -> dict:
    manifest = read_json(manifest_path)
    matches = [row for row in manifest.get("archives", []) if row.get("name") == archive_name]
    if len(matches) != 1:
        raise GuardError(f"archive absent or duplicated in manifest: {archive_name}")
    members = matches[0].get("members")
    if not isinstance(members, list) or not members:
        raise GuardError(f"archive has no member whitelist: {archive_name}")
    for row in members:
        rel = _safe_rel(row.get("path", ""))
        target = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(target):
            raise GuardError(f"extracted member missing: {rel}")
        if os.path.getsize(target) != int(row.get("size_bytes", -1)):
            raise GuardError(f"size mismatch for extracted member {rel}")
        _require_hash(sha256_file(target), row.get("sha256"), rel)
    return {"archive": archive_name, "n_members": len(members), "verified": True}


def validate_manifest_contract(manifest_path: str, contract_path: str) -> dict:
    manifest, contract = read_json(manifest_path), read_json(contract_path)
    if manifest.get("schema") != "E1-runpod-bundle-v1":
        raise GuardError("wrong bundle manifest schema")
    if contract.get("schema") == "E1-runpod-profiling-release-v1":
        transport = contract.get("transport", {})
        if (transport.get("contains_test") is not False
                or transport.get("split_whitelist") != ["train", "val"]
                or manifest.get("contains_test") is not False
                or manifest.get("split_whitelist") != ["train", "val"]):
            raise GuardError("release and bundle must be exactly train,val without test")
        if sha256_file(manifest_path) != transport.get("bundle_manifest_sha256"):
            raise GuardError("bundle manifest hash does not match sealed release")
        archives = manifest.get("archives", [])
        expected = transport.get("data_archive", {})
        matches = [row for row in archives if row.get("name") == expected.get("name")]
        if len(archives) != 1 or len(matches) != 1:
            raise GuardError("sealed release requires exactly one data archive")
        archive = matches[0]
        if (archive.get("sha256") != expected.get("sha256")
                or len(archive.get("members", [])) != int(expected.get("members", -1))):
            raise GuardError("data archive identity does not match sealed release")
        return {"contains_test": False, "split_whitelist": ["train", "val"],
                "manifest_sha256": transport["bundle_manifest_sha256"],
                "archive_sha256": archive["sha256"]}
    if contract.get("schema") != "E1-reduced-predictability-contract-v1":
        raise GuardError("wrong reduced campaign contract schema")
    if manifest.get("split_whitelist") != ["train", "val"]:
        raise GuardError("bundle split whitelist must be exactly train,val")
    data = contract.get("data", {})
    source = manifest.get("source_contract", manifest)
    source_index = source.get("base_index_sha256", manifest.get("source_index_sha256"))
    if source_index != data.get("index_sha256"):
        raise GuardError("bundle source index hash does not match contract")
    counts = {"train": int(data.get("train_games", -1)), "val": int(data.get("val_games", -1)),
              "test": int(data.get("test_games", -1))}
    source_train, source_val = source.get("n_train_games"), source.get("n_val_games")
    if (counts["test"] != 0 or int(manifest.get("n_games", -1)) != counts["train"] + counts["val"]
            or source_train not in (None, counts["train"]) or source_val not in (None, counts["val"])):
        raise GuardError(f"bundle game counts do not match train/val contract: {counts}")
    projectile = data.get("projectiles", {})
    if (int(manifest.get("n_rows", -1)) != int(projectile.get("shape", [-1])[0])
            or source.get("n_rows", manifest.get("n_rows")) != manifest.get("n_rows")):
        raise GuardError("bundle n_rows does not match projectile contract")
    members = [member for archive in manifest.get("archives", []) for member in archive.get("members", [])]
    projectile_members = [row for row in members if row.get("path", "").endswith("/projectiles.npy")]
    source_projectile = source.get("projectiles_sha256", projectile.get("sha256"))
    if (len(projectile_members) != 1 or projectile_members[0].get("sha256") != projectile.get("sha256")
            or source_projectile != projectile.get("sha256")):
        raise GuardError("bundle projectile sidecar hash does not match contract")
    vocab_hash = data.get("vocab_sha256")
    if vocab_hash:
        vocab_members = [row for row in members if row.get("path") == "e1_full_trval/vocab.json"]
        if len(vocab_members) != 1 or vocab_members[0].get("sha256") != vocab_hash:
            raise GuardError("bundle vocab hash does not match contract")
        if source.get("vocab_sha256", vocab_hash) != vocab_hash:
            raise GuardError("bundle source vocab hash does not match contract")
    return {"split_counts": counts, "contains_test": False,
            "index_sha256": data.get("index_sha256"), "sidecar_sha256": projectile.get("sha256")}


def _write_json(path: str, value) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(value, fh, indent=2, sort_keys=True)
        fh.write("\n")


def create_bundle_manifest(output: str, bundle_dir: str, code_archive: str, data_archive: str,
                           cache_dir: str, projectiles: str, contract_path: str, command: str) -> dict:
    payload = validate_payload(cache_dir, projectiles, contract_path)
    rows = []
    for archive, split in ((code_archive, "none"), (data_archive, "train,val")):
        rel = os.path.relpath(archive, bundle_dir).replace("\\", "/")
        _safe_rel(rel)
        rows.append({"path": rel, "size": os.path.getsize(archive), "sha256": sha256_file(archive),
                     "split": split})
    payload_files = []
    for root, _dirs, files in os.walk(cache_dir):
        for name in sorted(files):
            full = os.path.join(root, name)
            rel = "cache/" + os.path.relpath(full, cache_dir).replace("\\", "/")
            payload_files.append({"path": rel, "size": os.path.getsize(full), "sha256": sha256_file(full),
                                  "split": "train,val"})
    payload_files.append({"path": "items/projectiles.npy", "size": os.path.getsize(projectiles),
                          "sha256": sha256_file(projectiles), "split": "train,val"})
    manifest = {"schema": "E1-runpod-bundle-v1", "contains_test": False, "logical_command": command,
                "files": rows, "payload_files": payload_files, **payload}
    _write_json(output, manifest)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("validate-payload")
    p.add_argument("--cache", required=True); p.add_argument("--projectiles", required=True)
    p.add_argument("--contract", required=True)
    s = sub.add_parser("verify-seal")
    s.add_argument("--repo", required=True); s.add_argument("--seal", required=True)
    m = sub.add_parser("verify-manifest")
    m.add_argument("--manifest", required=True); m.add_argument("--base-dir", required=True)
    r = sub.add_parser("verify-receipt")
    r.add_argument("--receipt", required=True); r.add_argument("--max-age-seconds", type=int, default=3600)
    cr = sub.add_parser("create-receipt")
    cr.add_argument("--output", required=True); cr.add_argument("--metadata-json", required=True)
    cr.add_argument("--checks-json", required=True)
    x = sub.add_parser("verify-extracted")
    x.add_argument("--manifest", required=True); x.add_argument("--archive", required=True)
    x.add_argument("--root", required=True)
    vc = sub.add_parser("validate-manifest-contract")
    vc.add_argument("--manifest", required=True); vc.add_argument("--contract", required=True)
    c = sub.add_parser("create-manifest")
    for name in ("bundle-dir", "code-archive", "data-archive", "cache", "projectiles", "contract", "output"):
        c.add_argument("--" + name, required=True)
    c.add_argument("--logical-command", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "validate-payload":
        result = validate_payload(args.cache, args.projectiles, args.contract)
    elif args.cmd == "verify-seal":
        result = verify_campaign_seal(args.repo, args.seal)
    elif args.cmd == "verify-manifest":
        result = verify_bundle_manifest(args.manifest, args.base_dir)
    elif args.cmd == "verify-receipt":
        result = verify_preflight_receipt(args.receipt, args.max_age_seconds)
    elif args.cmd == "create-receipt":
        result = create_preflight_receipt(args.output, json.loads(args.metadata_json),
                                          json.loads(args.checks_json))
    elif args.cmd == "verify-extracted":
        result = verify_extracted(args.manifest, args.archive, args.root)
    elif args.cmd == "validate-manifest-contract":
        result = validate_manifest_contract(args.manifest, args.contract)
    else:
        result = create_bundle_manifest(args.output, args.bundle_dir, args.code_archive, args.data_archive,
                                        args.cache, args.projectiles, args.contract, args.logical_command)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except GuardError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        raise SystemExit(2)
