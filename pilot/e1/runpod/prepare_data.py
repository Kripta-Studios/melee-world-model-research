"""Construye bundles RunPod reproducibles sin test ni rutas locales privadas."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import numpy as np

SCHEMA = "E1-runpod-bundle-v1"
CACHE_ARC = "e1_full_trval"
PROJECTILES_ARC = "e1_full_trval_projectiles"
GAME_KEYS = ("sha1", "split", "stage", "start", "n")
INDEX_KEYS = ("n_rows", "split_key", "split_name")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def read_index(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def game_identity(index: dict) -> list[tuple]:
    return [tuple(game[key] for key in GAME_KEYS) for game in index.get("games", [])]


def validate_trval_index(index: dict) -> None:
    games = index.get("games", [])
    if not games or index.get("contains_test") is not False:
        raise ValueError("la caché debe declarar contains_test=false y contener partidas")
    if set(game.get("split") for game in games) != {"train", "val"}:
        raise ValueError("el payload admite exactamente splits train/val")
    if any("test" in str(value).lower() for game in games for value in (game.get("split"),)):
        raise ValueError("split test prohibido en payload RunPod")
    starts = [int(game["start"]) for game in games]
    lengths = [int(game["n"]) for game in games]
    if starts[0] != 0 or any(b != a + n for a, n, b in zip(starts, lengths, starts[1:])):
        raise ValueError("layout de caché no contiguo")
    if starts[-1] + lengths[-1] != int(index.get("n_rows", -1)):
        raise ValueError("n_rows no coincide con el layout")
    sha1s = [game["sha1"] for game in games]
    if len(set(sha1s)) != len(sha1s):
        raise ValueError("sha1 duplicado en layout")


def sanitized_index(index: dict, fields: dict) -> dict:
    validate_trval_index(index)
    clean = {key: index[key] for key in INDEX_KEYS}
    clean.update(schema="E1-runpod-cache-index-v1", splits=["train", "val"], contains_test=False,
                 fields=fields,
                 games=[{key: game[key] for key in GAME_KEYS} for game in index["games"]])
    return clean


def array_descriptors(cache: Path, fields: dict) -> list[dict]:
    rows = []
    for name in sorted(fields):
        path = cache / f"{name}.npy"
        arr = np.load(path, mmap_mode="r")
        rows.append(dict(path=path.name, sha256=sha256_file(path), size_bytes=path.stat().st_size,
                         dtype=str(arr.dtype), shape=list(arr.shape)))
    return rows


def descriptor_digest(rows: list[dict]) -> str:
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def validate_source_lock(lock: dict, base_cache: Path, projectile_cache: Path, base_index: dict,
                         projectile_index: dict, arrays: list[dict]) -> dict:
    if lock.get("schema") != "E1-runpod-source-lock-v1":
        raise ValueError("source lock RunPod inválido")
    vocab_path, projectile_path = base_cache / "vocab.json", projectile_cache / "projectiles.npy"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    projectile = np.load(projectile_path, mmap_mode="r")
    actual = dict(base_index_sha256=sha256_file(base_cache / "index.json"),
                  projectile_index_sha256=sha256_file(projectile_cache / "index.json"),
                  game_identity_sha256=hashlib.sha256(canonical_json(game_identity(base_index))).hexdigest(),
                  base_arrays_digest=descriptor_digest(arrays), vocab_sha256=sha256_file(vocab_path),
                  projectiles_sha256=sha256_file(projectile_path), n_rows=int(base_index["n_rows"]),
                  n_train_games=sum(g["split"] == "train" for g in base_index["games"]),
                  n_val_games=sum(g["split"] == "val" for g in base_index["games"]),
                  split_key=base_index.get("split_key"), split_name=base_index.get("split_name"),
                  vocab_sizes={key: len(vocab[key]) for key in ("actions", "sticks", "csticks")},
                  projectiles_dtype=str(projectile.dtype), projectiles_shape=list(projectile.shape))
    for key, value in actual.items():
        if lock.get(key) != value:
            raise ValueError(f"fuente RunPod no coincide con lock en {key}")
    if game_identity(base_index) != game_identity(projectile_index):
        raise ValueError("index items no es exactamente equivalente al base")
    return actual


def _tar_info(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name.replace("\\", "/"))
    info.size = size
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mode = 0o644
    return info


def write_tar(path: Path, entries: list[tuple[str, Path | bytes]]) -> list[dict]:
    members = []
    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as tf:
        for arcname, source in sorted(entries):
            if isinstance(source, bytes):
                digest, size = hashlib.sha256(source).hexdigest(), len(source)
                tf.addfile(_tar_info(arcname, size), io.BytesIO(source))
            else:
                digest, size = sha256_file(source), source.stat().st_size
                with source.open("rb") as fh:
                    tf.addfile(_tar_info(arcname, size), fh)
            members.append(dict(path=arcname.replace("\\", "/"), size_bytes=size, sha256=digest))
    return members


def restore_and_verify(tar_path: Path, members: list[dict], destination: Path) -> None:
    expected = {item["path"]: item for item in members}
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(tar_path, "r") as tf:
        actual = {member.name for member in tf.getmembers()}
        if actual != set(expected) or any(not member.isfile() for member in tf.getmembers()):
            raise ValueError("contenido del tar fuera de whitelist")
        for member in tf.getmembers():
            target = destination.joinpath(*Path(member.name).parts)
            if destination.resolve() not in target.resolve().parents:
                raise ValueError("ruta insegura en tar")
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tf.extractfile(member)
            if source is None:
                raise ValueError(f"miembro no regular: {member.name}")
            with target.open("wb") as out:
                shutil.copyfileobj(source, out, 8 << 20)
            item = expected[member.name]
            if target.stat().st_size != item["size_bytes"] or sha256_file(target) != item["sha256"]:
                raise ValueError(f"restore alterado: {member.name}")


def compress_zstd(tar_path: Path, level=5) -> Path:
    zstd = shutil.which("zstd")
    if not zstd:
        raise RuntimeError("zstd CLI no disponible")
    out = tar_path.with_suffix(tar_path.suffix + ".zst")
    subprocess.run([zstd, f"-{level}", "-T0", "--no-progress", "-f", str(tar_path), "-o", str(out)],
                   check=True)
    return out


def decompress_zstd(compressed: Path, output: Path) -> None:
    zstd = shutil.which("zstd")
    if not zstd:
        raise RuntimeError("zstd CLI no disponible")
    subprocess.run([zstd, "-d", "--no-progress", "-f", str(compressed), "-o", str(output)], check=True)


def prepare(base_cache: Path, projectile_cache: Path, out_dir: Path, evidence_path: Path,
            source_lock: dict) -> dict:
    base_cache, projectile_cache = base_cache.resolve(), projectile_cache.resolve()
    base_index, projectile_index = read_index(base_cache / "index.json"), read_index(projectile_cache / "index.json")
    validate_trval_index(base_index)
    validate_trval_index(projectile_index)
    if game_identity(base_index) != game_identity(projectile_index):
        raise ValueError("sidecar de proyectiles desalineado de la caché full")
    fields = dict(base_index.get("fields", {}))
    arrays = array_descriptors(base_cache, fields)
    locked_source = validate_source_lock(source_lock, base_cache, projectile_cache, base_index,
                                         projectile_index, arrays)
    expected_base_files = {name + ".npy" for name in fields} | {"index.json", "vocab.json"}
    actual_base_files = {path.name for path in base_cache.iterdir() if path.is_file()}
    if actual_base_files != expected_base_files:
        raise ValueError(f"archivos de caché fuera de whitelist: {sorted(actual_base_files ^ expected_base_files)}")
    projectile_path = projectile_cache / "projectiles.npy"
    shape = np.load(projectile_path, mmap_mode="r").shape
    if shape != tuple(source_lock["projectiles_shape"]):
        raise ValueError(f"shape de sidecar inválida: {shape}")

    clean_index = sanitized_index(base_index, fields)
    side_index = sanitized_index(base_index, {"projectiles": "f4[N,4,7]"})
    index_bytes, side_index_bytes = canonical_json(clean_index), canonical_json(side_index)
    data_entries: list[tuple[str, Path | bytes]] = [
        (f"{CACHE_ARC}/index.json", index_bytes),
        (f"{CACHE_ARC}/vocab.json", base_cache / "vocab.json"),
        (f"{PROJECTILES_ARC}/index.json", side_index_bytes),
        (f"{PROJECTILES_ARC}/projectiles.npy", projectile_path),
    ]
    data_entries += [(f"{CACHE_ARC}/{name}", base_cache / name) for name in sorted(expected_base_files)
                     if name.endswith(".npy")]

    out_dir.mkdir(parents=True, exist_ok=True)
    data_tar = out_dir / "e1_full_trval_data.tar"
    data_members = write_tar(data_tar, data_entries)
    compressed = compress_zstd(data_tar)
    payload_index_sha = next(item["sha256"] for item in data_members if item["path"] == f"{CACHE_ARC}/index.json")
    payload_side_index_sha = next(item["sha256"] for item in data_members
                                  if item["path"] == f"{PROJECTILES_ARC}/index.json")
    raw_archive = dict(name=data_tar.name, size_bytes=data_tar.stat().st_size,
                       sha256=sha256_file(data_tar), members=data_members, codec="tar")
    transport = dict(name=compressed.name, size_bytes=compressed.stat().st_size,
                     sha256=sha256_file(compressed), codec="tar+zstd", level=5, threads="all",
                     members=data_members)
    manifest = dict(schema=SCHEMA, contains_test=False, mount_root="/workspace/data",
                    cache_path=f"/workspace/data/{CACHE_ARC}",
                    projectiles_path=f"/workspace/data/{PROJECTILES_ARC}/projectiles.npy",
                    split_whitelist=["train", "val"], n_games=len(base_index["games"]),
                    n_rows=int(base_index["n_rows"]),
                    game_identity_sha256=hashlib.sha256(canonical_json(game_identity(base_index))).hexdigest(),
                    source_lock_sha256=hashlib.sha256(canonical_json(source_lock)).hexdigest(),
                    source_contract=locked_source,
                    index_equivalence=dict(source_sha256=locked_source["base_index_sha256"],
                                           sanitized_sha256=payload_index_sha,
                                           sidecar_source_sha256=locked_source["projectile_index_sha256"],
                                           sidecar_sanitized_sha256=payload_side_index_sha,
                                           exact_game_identity=True, private_paths_removed=True),
                    base_arrays=arrays, archives=[transport], transport=transport,
                    provenance=dict(raw_tar_name=data_tar.name, raw_tar_size_bytes=raw_archive["size_bytes"],
                                    raw_tar_sha256=raw_archive["sha256"]))
    manifest_path = out_dir / "bundle_manifest.json"
    manifest_path.write_bytes(canonical_json(manifest))
    checksum_lines = [f"{sha256_file(path)}  {path.name}" for path in (compressed, manifest_path)]
    (out_dir / "manifest.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="ascii", newline="\n")

    with tempfile.TemporaryDirectory(prefix="e1-runpod-restore-", dir=out_dir) as tmp:
        restored_tar = Path(tmp) / "restored.tar"
        decompress_zstd(compressed, restored_tar)
        if sha256_file(restored_tar) != raw_archive["sha256"]:
            raise ValueError("el zstd no restaura exactamente el tar sellado")
        restore_and_verify(restored_tar, data_members, Path(tmp) / "data")
        restored_cache = read_index(Path(tmp) / "data" / CACHE_ARC / "index.json")
        restored_side = read_index(Path(tmp) / "data" / PROJECTILES_ARC / "index.json")
        if game_identity(restored_cache) != game_identity(restored_side):
            raise ValueError("restore perdió alineación del sidecar")

    evidence = dict(schema=SCHEMA, bundle_manifest_sha256=sha256_file(manifest_path),
                    data_tar_sha256=raw_archive["sha256"],
                    data_tar_size_bytes=data_tar.stat().st_size,
                    transport_name=compressed.name, transport_sha256=manifest["transport"]["sha256"],
                    transport_size_bytes=compressed.stat().st_size,
                    n_games=manifest["n_games"], n_rows=manifest["n_rows"], splits=["train", "val"],
                    game_identity_sha256=manifest["game_identity_sha256"], restore_verified=True,
                    cache_mount=manifest["cache_path"], projectiles_mount=manifest["projectiles_path"])
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_bytes(canonical_json(evidence))
    return manifest


def main(argv=None):
    root = Path(__file__).resolve().parents[3]
    data_root = os.environ.get("E0_DATA")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-cache", default=(str(Path(data_root) / "cache/e1_v1_trval") if data_root else None),
                    required=not data_root)
    ap.add_argument("--projectile-cache",
                    default=(str(Path(data_root) / "cache/e1_v1_trval_items") if data_root else None),
                    required=not data_root)
    ap.add_argument("--out", default=(str(Path(data_root) / "runpod_bundle") if data_root else None),
                    required=not data_root)
    ap.add_argument("--evidence", default=str(root / "evidence/E1/runpod_bundle.json"))
    ap.add_argument("--source-lock", default=str(root / "evidence/E1/runpod_source_lock.json"))
    args = ap.parse_args(argv)
    source_lock = json.loads(Path(args.source_lock).read_text(encoding="utf-8"))
    manifest = prepare(Path(args.base_cache), Path(args.projectile_cache), Path(args.out), Path(args.evidence),
                       source_lock)
    print(json.dumps({"archive": {k: manifest["archives"][0][k] for k in ("name", "size_bytes", "sha256")},
                      "transport": manifest["transport"], "n_games": manifest["n_games"],
                      "n_rows": manifest["n_rows"]}, indent=2))


if __name__ == "__main__":
    main()
