"""Append-only records, content hashes and canonical serialization."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def append(path, record):
    import fcntl
    with Path(path).open("ab") as dst:
        fcntl.flock(dst.fileno(), fcntl.LOCK_EX)
        dst.write(canonical(record) + b"\n")
        dst.flush()
        os.fsync(dst.fileno())


def records(path):
    with Path(path).open(encoding="utf8") as src:
        return [json.loads(line) for line in src if line.strip()]


def publication(path, payload):
    """Exclusive publication. Never truncate a previously frozen file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as dst:
        dst.write(payload)
        dst.flush()
        os.fsync(dst.fileno())


def code_files(root):
    root = Path(root)
    for folder, dirs, names in os.walk(root, onerror=_raise):
        parent = Path(folder)
        dirs[:] = sorted(d for d in dirs if d not in (".git", ".venv", "__pycache__", ".pytest_cache")
                         and not (parent == root and d in ("vendor", "data", "registry", "experiments")))
        for name in dirs + names:
            if (parent / name).is_symlink():
                raise ValueError(f"unexpected link in code tree: {parent / name}")
        for name in sorted(names):
            p = parent / name
            if not p.is_file():
                raise ValueError(f"unexpected non-file: {p}")
            yield p


def _raise(error):
    raise error


def tree(root):
    return {p.relative_to(root).as_posix(): file_sha(p) for p in code_files(root)}


def code_revision():
    return sha({v: tree(Path(os.environ[v])) for v in ("DWM", "MD")})
