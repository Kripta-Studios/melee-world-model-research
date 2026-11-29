"""Fail-closed verification of the published contact-policy release."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import torch

from contact_policy import FEATURE_NAMES, MACROS, OUTCOMES, decode_macro

ROOT = Path(__file__).parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((ROOT / "weights" / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        actual = sha256(ROOT / "weights" / name)
        if actual != digest:
            raise SystemExit(f"hash mismatch: {name}: {actual}")
    private_markers = (b"Users", b"KriptaStudios", b"melee-data", b"C:", b"D:",
                       "Álvaro".encode())
    for name in ("contact_policy.ts", "contact_policy.pt"):
        with zipfile.ZipFile(ROOT / "weights" / name) as archive:
            for member in archive.namelist():
                payload = archive.read(member)
                if member.endswith(".debug_pkl") or any(x.lower() in payload.lower() for x in private_markers):
                    raise SystemExit(f"private/debug serialization payload: {name}:{member}")
    abi = json.loads((ROOT / "weights" / "abi.json").read_text())
    if abi["tensor"]["ordered_features"] != list(FEATURE_NAMES):
        raise SystemExit("feature ABI mismatch")
    if abi["macro_enum"] != list(MACROS) or abi["outcome_enum"] != list(OUTCOMES):
        raise SystemExit("class ABI mismatch")
    # A byte buffer avoids libtorch's Windows narrow-path handling on user names
    # containing non-ASCII characters.
    model = torch.jit.load(io.BytesIO((ROOT / "weights" / "contact_policy.ts").read_bytes()),
                           map_location="cpu")
    macro, outcome = model(torch.zeros(1, len(FEATURE_NAMES)))
    if tuple(macro.shape) != (1, len(MACROS)) or tuple(outcome.shape) != (1, len(OUTCOMES)):
        raise SystemExit("TorchScript output ABI mismatch")
    if not torch.isfinite(macro).all() or not torch.isfinite(outcome).all():
        raise SystemExit("non-finite TorchScript output")
    if any(len(decode_macro(i, True)) != 4 for i in range(len(MACROS))):
        raise SystemExit("macro decoder horizon mismatch")
    print(json.dumps({"status": "PASS", "files": len(manifest["files"]),
                      "input_shape": [1, len(FEATURE_NAMES)],
                      "output_shapes": [list(macro.shape), list(outcome.shape)]}))


if __name__ == "__main__":
    main()

