#!/usr/bin/env python3
"""Build the E1 checkpoint release asset without embedding source paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.torch_version import TorchVersion


LOCAL_RUNS = {
    "local_bc_scratch_s0_500": "e1_local_bc_e2e_train_s0_20261129-021447",
    "local_bc_w0s_frozen_s0_500": "e1_local_bc_on_w0s_s0_20261129-020404",
    "local_bc_w1l_frozen_s0_500": "e1_local_bc_on_w1l_s0_20261129-020706",
}
MAC_INITIAL_RUNS = {
    "mac_bc_scratch_s0_500": "mac_bc_scratch_s0_20261129-032711",
    "mac_bc_w1l_full_ft_s0_500": "mac_bc_w1l_full_ft_fixed_s0_20261129-033036",
    "mac_bc_w1l_frozen_s0_500": "mac_bc_w1l_frozen_fixed_s0_20261129-033109",
}
MAC_MULTI_RUNS = {
    f"mac_bc_{arm}_s{seed}_2000": f"mac_ms_bc_{arm}_s{seed}_{stamp}"
    for seed, stamps in {
        1: ("20261129-033729", "20261129-033859"),
        2: ("20261129-033959", "20261129-034059"),
        3: ("20261129-034158", "20261129-034258"),
    }.items()
    for arm, stamp in zip(("scratch", "w1l_full_ft"), stamps)
}

PRIVATE_CONFIG_KEYS = {"cache", "runs_root", "run_dir", "init_encoder", "host"}
FIXED_ZIP_TIME = (2026, 11, 29, 0, 0, 0)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checkpoint(path: Path) -> dict:
    with torch.serialization.safe_globals([TorchVersion]):
        value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, dict) or "model" not in value:
        raise ValueError(f"Unexpected checkpoint structure: {path.name}")
    return value


def sanitized_config(path: Path) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))

    def visit(value):
        if isinstance(value, dict):
            return {
                key: f"<redacted:{key}>" if key in PRIVATE_CONFIG_KEYS else visit(child)
                for key, child in value.items()
            }
        if isinstance(value, list):
            return [visit(child) for child in value]
        return value

    return visit(cfg)


def add_model(staging: Path, model_id: str, source_dir: Path, family: str) -> dict:
    checkpoint_path = source_dir / "ckpt.pt"
    config_path = source_dir / "config.json"
    if not checkpoint_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"Missing source artifact for {model_id}")

    checkpoint = load_checkpoint(checkpoint_path)
    source_state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in checkpoint["model"].items()
    }
    model_dir = staging / "models" / model_id
    model_dir.mkdir(parents=True)
    tensor_path = model_dir / "model.safetensors"
    save_file(
        source_state,
        tensor_path,
        # A single metadata key keeps the safetensors header deterministic;
        # model identity and provenance belong in MANIFEST.json.
        metadata={"format": "pt"},
    )
    reloaded = load_file(tensor_path, device="cpu")
    if set(source_state) != set(reloaded):
        raise AssertionError(f"Key mismatch after reload: {model_id}")
    mismatches = [
        name for name in source_state
        if source_state[name].dtype != reloaded[name].dtype
        or source_state[name].shape != reloaded[name].shape
        or not torch.equal(source_state[name], reloaded[name])
    ]
    if mismatches:
        raise AssertionError(f"Tensor mismatch after reload: {model_id}: {mismatches[:3]}")

    cfg = sanitized_config(config_path)
    (model_dir / "config.json").write_text(
        json.dumps(cfg, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for optional in ("eval_info.json", "timing.json"):
        src = source_dir / optional
        if src.is_file():
            value = json.loads(src.read_text(encoding="utf-8"))
            (model_dir / optional).write_text(
                json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )

    return {
        "id": model_id,
        "family": family,
        "source_checkpoint_sha256": sha256(checkpoint_path),
        "safetensors_sha256": sha256(tensor_path),
        "safetensors_bytes": tensor_path.stat().st_size,
        "tensor_count": len(source_state),
        "checkpoint_step": checkpoint.get("step"),
        "checkpoint_val_loss": checkpoint.get("val_loss"),
        "reload_parity": {
            "result": "exact",
            "method": "same keys, dtype, shape, and torch.equal for every tensor",
        },
    }


def write_readme(staging: Path, count: int) -> None:
    text = f"""# E1 model checkpoints

This release asset contains {count} checkpoints trained by Kripta-Studios for E1.
It includes the valid local and Mac BC arms (including the three-seed, 2,000-step
contrast) and the W0-S/W1-L source encoders. It excludes invalid/smoke runs,
datasets, replay files, ISOs, credentials, machine paths, and all external Faynt
weights.

Each `models/<id>/model.safetensors` is a plain PyTorch state dict. Load it with:

```python
from safetensors.torch import load_file
state_dict = load_file("models/<id>/model.safetensors", device="cpu")
model.load_state_dict(state_dict, strict=True)
```

Architecture definitions and experiment evidence live in the accompanying
repository. Config files have machine-specific path/hostname fields replaced by
`<redacted:...>`; training hyperparameters are unchanged. `MANIFEST.json` records
the original checkpoint hash, converted-file hash, and exact tensor reload parity.

No independent test/holdout data or metrics are included. This bundle itself does
not add a license grant; consult the repository/release license chosen by the owner.
"""
    (staging / "README.md").write_text(text, encoding="utf-8", newline="\n")


def deterministic_zip(source: Path, destination: Path) -> None:
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(p for p in source.rglob("*") if p.is_file()):
            rel = path.relative_to(source).as_posix()
            info = zipfile.ZipInfo(rel, FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, path.read_bytes(), compresslevel=9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--mac-initial-root", type=Path, required=True)
    parser.add_argument("--mac-multiseed-root", type=Path, required=True)
    parser.add_argument("--w0s-dir", type=Path, required=True)
    parser.add_argument("--w1l-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "e1-owned-checkpoints-20261129-v2.zip"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")

    with tempfile.TemporaryDirectory(prefix="e1-checkpoint-release-") as tmp:
        staging = Path(tmp) / "e1-owned-checkpoints-20261129"
        staging.mkdir()
        records = []
        for model_id, rel in LOCAL_RUNS.items():
            records.append(add_model(staging, model_id, args.local_root / rel, "local-valid-bc"))
        for model_id, rel in MAC_INITIAL_RUNS.items():
            records.append(add_model(staging, model_id, args.mac_initial_root / rel, "mac-valid-bc-500"))
        for model_id, rel in MAC_MULTI_RUNS.items():
            records.append(add_model(staging, model_id, args.mac_multiseed_root / rel, "mac-valid-bc-2000"))
        records.append(add_model(staging, "encoder_w0s_source_s0", args.w0s_dir, "owned-source-encoder"))
        records.append(add_model(staging, "encoder_w1l_source_s0", args.w1l_dir, "owned-source-encoder"))

        write_readme(staging, len(records))
        manifest = {
            "schema": "kripta-e1-owned-checkpoint-release-v1",
            "created_date": "2026-11-29",
            "model_count": len(records),
            "scope": {
                "included": "12 valid BC arms plus owned W0-S and W1-L source encoders",
                "excluded": [
                    "invalid and smoke runs", "datasets and replay files", "ISOs",
                    "credentials and private machine paths", "external Faynt weights",
                    "independent test/holdout data and metrics",
                ],
            },
            "models": sorted(records, key=lambda item: item["id"]),
        }
        (staging / "MANIFEST.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        deterministic_zip(staging, output)

    sidecar = args.out_dir / f"{output.name}.sha256"
    sidecar.write_text(f"{sha256(output)}  {output.name}\n", encoding="ascii", newline="\n")
    print(json.dumps({"zip": str(output), "bytes": output.stat().st_size, "sha256": sha256(output)}, indent=2))


if __name__ == "__main__":
    main()
