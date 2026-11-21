"""Escanea archives fijados y produce sólo candidatos administrativos del test independiente.

No inspecciona resultados ni evalúa modelos. Los nombres internos del tar nunca se escriben:
el inventario conserva únicamente su índice y SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E0 = os.path.abspath(os.path.join(HERE, "..", "e0"))
sys.path.insert(0, E0)

import splits  # noqa: E402
import stream_filter  # noqa: E402


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_npz(path: str, arrs: dict, meta: dict) -> None:
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, meta_json=np.array(json.dumps(meta)), **arrs)
    os.replace(tmp, path)


def scan_archive(archive_path: str, tarball: str, revision: str, stage_ids: set[int],
                 slp_dir: str, parsed_dir: str, *, classify_fn=stream_filter.classify,
                 parse_fn=None, prefix_hash_fn=splits.prefix_hash) -> list[dict]:
    """Recorre un archive completo y materializa sólo candidatos elegibles por el plan."""
    if parse_fn is None:
        import parse_a6
        parse_fn = parse_a6.parse_game
    os.makedirs(slp_dir, exist_ok=True)
    os.makedirs(parsed_dir, exist_ok=True)
    rows = []
    with tarfile.open(archive_path, mode="r:gz") as tf:
        for member_index, member in enumerate(tf):
            if not member.isfile() or not member.name.lower().endswith(".slp"):
                continue
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            data = extracted.read()
            sha1 = hashlib.sha1(data).hexdigest()
            info = classify_fn(data)
            if (info.get("reason") is not None or int(info.get("stage", -1)) not in stage_ids
                    or splits.bucket(sha1) < 0.697):
                continue

            slp_path = os.path.join(slp_dir, sha1 + ".slp")
            if not os.path.exists(slp_path):
                tmp = slp_path + ".part"
                with open(tmp, "wb") as fh:
                    fh.write(data)
                os.replace(tmp, slp_path)
            arrs, meta = parse_fn(slp_path)
            if (meta.get("sha1") != sha1 or int(meta.get("stage", -1)) != int(info["stage"])
                    or str(meta.get("start_seed")) != str(info.get("start_seed"))):
                raise ValueError(f"identidad parseada incoherente para miembro {member_index}")
            prefix = prefix_hash_fn(arrs, 600)
            npz_path = os.path.join(parsed_dir, sha1 + ".npz")
            _write_npz(npz_path, arrs, meta)
            rows.append({
                "kind": "game", "tarball": tarball, "member_index": member_index,
                "member_path_sha256": hashlib.sha256(member.name.encode("utf-8")).hexdigest(),
                "member_size": int(member.size), "sha1": sha1,
                "start_seed": meta["start_seed"], "prefix_hash": prefix,
                "prefix_hash_n_rows": 600, "n_frames": int(meta["n_frames"]),
                "stage": int(meta["stage"]), "slippi_version": meta["slippi_version"],
                "parsed_sha256": sha256_file(npz_path), "eligible": True, "revision": revision,
            })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--tarball", required=True)
    ap.add_argument("--order", required=True, type=int)
    ap.add_argument("--size", required=True, type=int)
    ap.add_argument("--lfs-oid-sha256", required=True)
    ap.add_argument("--xet-hash", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--stage", action="append", type=int, required=True)
    ap.add_argument("--slp-dir", required=True)
    ap.add_argument("--parsed-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    actual_size = os.path.getsize(args.archive)
    actual_sha = sha256_file(args.archive)
    if actual_size != args.size or actual_sha != args.lfs_oid_sha256:
        raise ValueError(f"archive no coincide con metadata HF: size={actual_size}, sha256={actual_sha}")
    games = scan_archive(args.archive, args.tarball, args.revision, set(args.stage),
                         args.slp_dir, args.parsed_dir)
    archive = {
        "kind": "archive", "tarball": args.tarball, "order": args.order,
        "size_bytes": actual_size, "lfs_oid_sha256": args.lfs_oid_sha256,
        "xet_hash": args.xet_hash, "archive_sha256": actual_sha,
        "status": "complete", "revision": args.revision,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for row in [archive, *games]:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(tmp, args.out)
    print(json.dumps({"tarball": args.tarball, "eligible_candidates": len(games),
                      "archive_sha256": actual_sha}))


if __name__ == "__main__":
    main()
