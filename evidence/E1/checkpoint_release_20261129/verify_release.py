#!/usr/bin/env python3
"""Read-only verification for an E1 checkpoint release ZIP."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile

from safetensors.torch import load as load_safetensors


FORBIDDEN_TEXT = (
    "/users/", "c:\\", "d:\\", "melee-data", "alvaroschwiedop",
    "ghp_", "github_pat_", "sk-", "hf_", '"api_key":', '"password":',
    '"credential":', '"private_key":',
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as zf:
        names = zf.namelist()
        assert len(names) == len(set(names))
        assert all(not n.startswith(("/", "\\")) and ".." not in n.split("/") for n in names)
        assert not any(n.lower().endswith((".pt", ".pth", ".slp", ".iso")) for n in names)
        prefix = "" if "MANIFEST.json" in names else names[0].split("/", 1)[0] + "/"
        manifest = json.loads(zf.read(f"{prefix}MANIFEST.json"))
        assert manifest["model_count"] == 14 == len(manifest["models"])
        model_ids = {item["id"] for item in manifest["models"]}
        assert not any("faynt" in model_id.lower() for model_id in model_ids)

        checked_tensors = 0
        for item in manifest["models"]:
            name = f"{prefix}models/{item['id']}/model.safetensors"
            data = zf.read(name)
            assert digest(data) == item["safetensors_sha256"]
            tensors = load_safetensors(data)
            assert len(tensors) == item["tensor_count"]
            assert item["reload_parity"]["result"] == "exact"
            checked_tensors += len(tensors)

        scanned_text = 0
        for name in names:
            if not name.lower().endswith((".json", ".md", ".txt")):
                continue
            text = zf.read(name).decode("utf-8").lower()
            hits = [needle for needle in FORBIDDEN_TEXT if needle in text]
            assert not hits, f"Sensitive text in {name}: {hits}"
            if name.endswith("/config.json"):
                config = json.loads(text)
                for key in ("cache", "runs_root", "run_dir", "init_encoder"):
                    if key in config:
                        assert config[key] == f"<redacted:{key}>"
            scanned_text += 1

    print(json.dumps({
        "result": "PASS",
        "archive_sha256": digest(open(args.archive, "rb").read()),
        "entries": len(names),
        "models": len(model_ids),
        "tensors_reloaded": checked_tensors,
        "text_files_scanned": scanned_text,
        "private_path_or_secret_pattern_hits": 0,
        "external_faynt_model_ids": 0,
    }, indent=2))


if __name__ == "__main__":
    main()
