"""Prove that the delivery patch keeps its byte hash with core.autocrlf=true."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def run(*args, cwd: Path, capture: bool = False) -> str:
    result = subprocess.run(args, cwd=cwd, check=True, text=True,
                            capture_output=capture)
    return result.stdout.strip() if capture else ""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--attributes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source_hash = digest(args.patch)
    relative_patch = Path("deliverables/neutral2_upstream") / args.patch.name

    with tempfile.TemporaryDirectory(prefix="neutral2-autocrlf-") as td:
        root = Path(td)
        origin, checkout = root / "origin", root / "checkout"
        origin.mkdir()
        (origin / ".gitattributes").write_bytes(args.attributes.read_bytes())
        (origin / relative_patch).parent.mkdir(parents=True)
        (origin / relative_patch).write_bytes(args.patch.read_bytes())
        run("git", "init", "-q", cwd=origin)
        run("git", "config", "user.name", "Kripta-Studios", cwd=origin)
        run("git", "config", "user.email",
            "Kripta-Studios@users.noreply.github.com", cwd=origin)
        run("git", "add", ".gitattributes", relative_patch.as_posix(), cwd=origin)
        run("git", "commit", "-q", "-m", "test: pin patch bytes", cwd=origin)
        run("git", "clone", "-q", "-c", "core.autocrlf=true", str(origin),
            str(checkout), cwd=root)
        checked = checkout / relative_patch
        checked_hash = digest(checked)
        attrs = run("git", "check-attr", "text", "eol", "--",
                    relative_patch.as_posix(),
                    cwd=checkout, capture=True)
        if checked_hash != source_hash:
            raise AssertionError(f"patch hash changed: {source_hash} != {checked_hash}")
        if "text: unset" not in attrs or "eol: unset" not in attrs:
            raise AssertionError(f"patch is not marked binary: {attrs}")

    payload = {
        "schema": "neutral2_patch_autocrlf_portability.v1",
        "core.autocrlf": True,
        "patch": args.patch.name,
        "source_sha256": source_hash,
        "checkout_sha256": checked_hash,
        "exact_bytes_preserved": True,
        "git_check_attr": attrs.splitlines(),
    }
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
