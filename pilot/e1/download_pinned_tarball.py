"""Descarga reanudable de un tarball HF fijado y verificación contra LFS.

No abre ni enumera el tar: solo transfiere bytes a ``.part`` y, al terminar,
exige tamaño exacto y SHA-256 igual a ``lfs.oid`` antes del rename atómico.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request

CHUNK = 8 * 1024 * 1024
RANGE_SPAN = 64 * 1024 * 1024


def verify_file(path: str, expected_size: int, expected_sha256: str) -> dict:
    size = os.path.getsize(path)
    if size != expected_size:
        raise ValueError(f"tamaño {size} != {expected_size}")
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    digest = h.hexdigest()
    if digest.lower() != expected_sha256.lower():
        raise ValueError(f"SHA-256 {digest} != lfs.oid {expected_sha256}")
    return {"path": os.path.abspath(path), "size_bytes": size, "sha256": digest}


def download(repo: str, revision: str, remote_path: str, out: str, expected_size: int,
             expected_sha256: str, retries: int = 20) -> dict:
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if os.path.exists(out):
        return verify_file(out, expected_size, expected_sha256)
    part = out + ".part"
    url = (f"https://huggingface.co/datasets/{repo}/resolve/{revision}/"
           f"{urllib.parse.quote(remote_path, safe='/')}?download=true")
    errors = []
    consecutive_errors = 0
    while True:
        pos = os.path.getsize(part) if os.path.exists(part) else 0
        if pos == expected_size:
            break
        if pos > expected_size:
            raise ValueError(f".part excede el tamaño esperado: {pos} > {expected_size}")
        end = min(expected_size, pos + RANGE_SPAN) - 1
        headers = {"User-Agent": "research-data-client/0.2", "Accept-Encoding": "identity",
                   "Range": f"bytes={pos}-{end}"}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as resp:
                status = getattr(resp, "status", resp.getcode())
                if status != 206:
                    raise OSError(f"HTTP {status}, se esperaba 206 para {pos}-{end}")
                content_range = resp.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {pos}-{end}/"):
                    raise OSError(f"Content-Range inesperado: {content_range!r}")
                mode = "ab" if pos else "wb"
                with open(part, mode) as fh:
                    while True:
                        block = resp.read(CHUNK)
                        if not block:
                            break
                        fh.write(block)
                        pos += len(block)
                        if pos > expected_size:
                            raise ValueError(f"respuesta excede tamaño esperado: {pos} > {expected_size}")
                if pos != end + 1:
                    raise OSError(f"rango incompleto: terminó en {pos - 1}, se esperaba {end}")
                print(json.dumps({"file": remote_path, "bytes": pos,
                                  "expected": expected_size, "retry": consecutive_errors}), flush=True)
        except Exception as exc:  # noqa: BLE001 - reanudación de red deliberada
            errors.append(f"{type(exc).__name__}:{exc}"[:240])
            consecutive_errors += 1
            if consecutive_errors > retries:
                raise
            time.sleep(min(30, 2 * consecutive_errors))
            continue
        consecutive_errors = 0
        if pos == expected_size:
            break
    result = verify_file(part, expected_size, expected_sha256)
    os.replace(part, out)
    result["path"] = os.path.abspath(out)
    result.update(remote_path=remote_path, revision=revision, retries=len(errors), errors=errors)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--remote-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", required=True, type=int)
    ap.add_argument("--lfs-oid", required=True)
    ap.add_argument("--retries", type=int, default=20)
    a = ap.parse_args(argv)
    result = download(a.repo, a.revision, a.remote_path, a.out, a.size, a.lfs_oid, a.retries)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    main()
