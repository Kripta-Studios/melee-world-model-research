"""Build a minimal, auditable train/val-only bundle for the paired W1-L experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_games(index: dict, n_train: int, n_val: int) -> list[dict]:
    selected = []
    for split, limit in (("train", n_train), ("val", n_val)):
        games = sorted((g for g in index["games"] if g["split"] == split), key=lambda g: g["sha1"])
        if len(games) < limit:
            raise ValueError(f"only {len(games)} {split} games; requested {limit}")
        selected.extend(games[:limit])
    return selected


def build_subset(source: Path, dest: Path, n_train: int, n_val: int) -> dict:
    index_path = source / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if any(g["split"] not in {"train", "val"} for g in index["games"]):
        raise ValueError("source cache contains a non-train/val game")
    games = select_games(index, n_train, n_val)
    dest.mkdir(parents=True)
    new_games, cursor = [], 0
    for g in games:
        # Do not propagate local source paths into the portable artifact.
        clean = {k: v for k, v in g.items() if k not in {"source", "source_dir", "path"}}
        clean["start"] = cursor
        new_games.append(clean)
        cursor += int(g["n"])
    files = {}
    for src in sorted(source.glob("*.npy")):
        if src.name == "projectiles.npy":
            continue
        arr = np.load(src, mmap_mode="r")
        out = np.lib.format.open_memmap(dest / src.name, mode="w+", dtype=arr.dtype,
                                        shape=(cursor, *arr.shape[1:]))
        pos = 0
        for g in games:
            n, start = int(g["n"]), int(g["start"])
            out[pos:pos + n] = arr[start:start + n]
            pos += n
        del out
        files[src.name] = {"bytes": (dest / src.name).stat().st_size, "sha256": sha256(dest / src.name)}
    shutil.copy2(source / "vocab.json", dest / "vocab.json")
    files["vocab.json"] = {"bytes": (dest / "vocab.json").stat().st_size,
                           "sha256": sha256(dest / "vocab.json")}
    out_index = {k: v for k, v in index.items() if k != "games"}
    out_index["games"] = new_games
    (dest / "index.json").write_text(json.dumps(out_index, indent=2) + "\n", encoding="utf-8", newline="\n")
    files["index.json"] = {"bytes": (dest / "index.json").stat().st_size,
                           "sha256": sha256(dest / "index.json")}
    selection = "\n".join(f'{g["split"]} {g["sha1"]} {g["n"]}' for g in new_games) + "\n"
    return {"source_index_sha256": sha256(index_path), "selection_sha256": hashlib.sha256(selection.encode()).hexdigest(),
            "train_games": n_train, "val_games": n_val, "rows": cursor, "files": files}


def copy_code(repo: Path, dest: Path) -> list[str]:
    roots = [Path("pilot/e0"), Path("pilot/e1")]
    copied = []
    for root in roots:
        for src in sorted((repo / root).rglob("*")):
            if not src.is_file() or "__pycache__" in src.parts or src.suffix in {".pyc", ".pyo"}:
                continue
            rel = src.relative_to(repo)
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            copied.append(rel.as_posix())
    src = repo / "pilot/portable.py"
    target = dest / "pilot/portable.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)
    copied.append("pilot/portable.py")
    for name in ("LICENSE", "LICENSE.txt", "COPYING", "NOTICE"):
        if (repo / name).is_file():
            shutil.copy2(repo / name, dest / name)
            copied.append(name)
    return copied


def archive_dir(source: Path, target: Path, arcname: str) -> None:
    # gzip is slower than zstd but is available in every supported Python
    # image, so extraction has no bootstrap dependency.
    with tarfile.open(target, "w:gz", compresslevel=6) as tf:
        tf.add(source, arcname=arcname)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument("--train-games", type=int, default=512)
    ap.add_argument("--val-games", type=int, default=128)
    args = ap.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"output must be absent or empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    work = args.output / "_build"
    data, code = work / "data", work / "code"
    subset = build_subset(args.cache, data, args.train_games, args.val_games)
    copied = copy_code(args.repo.resolve(), code)
    archive_dir(data, args.output / "data.tar.gz", "data")
    archive_dir(code, args.output / "code.tar.gz", "repo")
    shutil.copy2(Path(__file__).with_name("run_w1_pair.sh"), args.output / "run_w1_pair.sh")
    manifest = {
        "schema": "e1-w1l-paired-action-ablation-v1", "splits": ["train", "val"],
        "test_or_holdout_included": False, "subset": subset, "code_files": copied,
        "experiment": {"seed": 1, "steps": 4883, "conditioned": "all W1-L inputs",
                       "control": "same inputs/capacity, action-conditioning vector multiplied by exact zero"},
    }
    for name in ("data.tar.gz", "code.tar.gz", "run_w1_pair.sh"):
        manifest.setdefault("artifacts", {})[name] = {"bytes": (args.output / name).stat().st_size,
                                                       "sha256": sha256(args.output / name)}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    shutil.rmtree(work)
    print(json.dumps({"output": str(args.output), "manifest_sha256": sha256(args.output / "manifest.json"),
                      "rows": subset["rows"]}))


if __name__ == "__main__":
    main()
