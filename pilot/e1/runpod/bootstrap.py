"""Bootstrap portable y smoke de imports para el snapshot RunPod E1."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
from pathlib import Path


def bootstrap(repo: Path, expect_torch=None, expect_cuda=None) -> dict:
    repo = repo.resolve()
    for path in (repo / "pilot/e1", repo / "pilot/e0/models", repo / "pilot/e0", repo / "pilot"):
        sys.path.insert(0, str(path))
    modules = ("portable", "common", "metrics", "floors", "splits", "predictability",
               "e1common", "data", "models", "probes", "evaluate", "train",
               "execution_seal", "reduced_campaign_runner")
    loaded = []
    for name in modules:
        importlib.import_module(name)
        loaded.append(name)
    import torch
    if expect_torch and not torch.__version__.startswith(expect_torch):
        raise RuntimeError(f"torch {torch.__version__} != template {expect_torch}")
    if expect_cuda and str(torch.version.cuda) != expect_cuda:
        raise RuntimeError(f"CUDA runtime {torch.version.cuda} != template {expect_cuda}")
    return dict(status="PASS", repo=str(repo), python=sys.version.split()[0], platform=platform.platform(),
                torch=torch.__version__, cuda_runtime=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                imports=loaded)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[3]))
    ap.add_argument("--expect-torch", help="en el Pod: 2.9.1")
    ap.add_argument("--expect-cuda", help="en el Pod: 12.8 (template cu1281)")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    result = bootstrap(Path(args.repo), args.expect_torch, args.expect_cuda)
    payload = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8", newline="\n")
    print(payload, end="")


if __name__ == "__main__":
    main()
