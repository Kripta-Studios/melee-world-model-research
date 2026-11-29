"""Export the paired W1-L checkpoints as a portable release ZIP."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import torch
from safetensors.torch import save_file


def sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def clean_config(config: dict) -> dict:
    c = dict(config)
    c["cache"] = "data/e1_w1_pair_subset"
    c["runs_root"] = None
    c.pop("run_dir", None)
    env = dict(c.get("env", {}))
    env.pop("host", None)
    env.pop("code_sha256_16", None)  # broad repo hash changed through unrelated packaging docs
    c["env"] = env
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--actions", type=Path, required=True)
    ap.add_argument("--zero-actions", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--panel-script", type=Path, required=True)
    ap.add_argument("--code-archive", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "w1-action-ablation-20261129"
        root.mkdir()
        manifest = {"schema": "e1-w1l-action-ablation-release-v1", "files": {}, "arms": {}}
        configs = {}
        for name, source in (("actions", args.actions), ("zero_actions", args.zero_actions)):
            ck = torch.load(source, map_location="cpu", weights_only=False)
            state = {k: v.detach().cpu().contiguous() for k, v in ck["model"].items()}
            cfg = clean_config(ck["config"])
            configs[name] = cfg
            cfg_path = root / f"{name}.config.json"
            cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")
            weights = root / f"{name}.safetensors"
            save_file(state, weights, metadata={"arm": name, "selected_step": str(ck["step"]),
                                                "selected_val_loss": repr(float(ck["val_loss"])),
                                                "config_sha256": sha(cfg_path)})
            manifest["arms"][name] = {"source_checkpoint_sha256": sha(source), "selected_step": ck["step"],
                                       "selected_val_loss": ck["val_loss"], "w1l_no_actions": cfg["w1l_no_actions"],
                                       "n_state_tensors": len(state), "n_state_values": sum(v.numel() for v in state.values())}
        ignored = {"name", "w1l_no_actions"}
        manifest["config_differences_excluding_intervention"] = {
            k: [configs["actions"].get(k), configs["zero_actions"].get(k)]
            for k in sorted(set(configs["actions"]) | set(configs["zero_actions"]))
            if k not in ignored and configs["actions"].get(k) != configs["zero_actions"].get(k)}
        shutil.copy2(args.panel, root / "fixed_panel.json")
        shutil.copy2(args.panel_script, root / "w1_pair_panel.py")
        shutil.copy2(args.code_archive, root / "code.tar.gz")
        readme = """# W1-L seed-1 paired action ablation

Both safetensors files contain the complete W1-L state dict (parameters and buffers).
The arms share seed, train/val subset, optimizer, 4,883 steps, architecture and capacity.
`zero_actions` multiplies the post-embedding action-conditioning vector by exact zero;
all encoded state, stage and targets remain. See `fixed_panel.json` for a deterministic
decoded-observable diagnostic. These metrics are not gameplay-performance evidence.

The primary preregistered comparison is `selected_val_loss` in `manifest.json`.
`code.tar.gz` is the portable source snapshot. Dataset identity and panel selection hashes
are recorded in `fixed_panel.json`; no test/holdout data or credentials are included.
"""
        (root / "README.md").write_text(readme, encoding="utf-8", newline="\n")
        for p in sorted(root.iterdir()):
            if p.name != "manifest.json":
                manifest["files"][p.name] = {"bytes": p.stat().st_size, "sha256": sha(p)}
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for p in sorted(root.iterdir()):
                zf.write(p, f"{root.name}/{p.name}")
    print(json.dumps({"output": str(args.output), "bytes": args.output.stat().st_size,
                      "sha256": sha(args.output)}))


if __name__ == "__main__":
    main()
