#!/usr/bin/env python3
"""Common real-future validation targets for both frozen checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from model import load_checkpoint  # noqa: E402
from train import Windows, subset  # noqa: E402
from meleebot.model import HEADS  # noqa: E402


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.inference_mode()
def one(model, batches):
    totals = {f"teacher_forced_nll_h{h}": 0.0 for h in range(1, 9)}
    totals.update({f"autoregressive_exact_h{h}": 0.0 for h in range(1, 9)})
    for name in HEADS:
        totals.update({f"autoregressive_acc_{name}_h{h}": 0.0 for h in range(1, 9)})
    for batch in batches:
        logits = model(batch)
        plan, _confidence = model.greedy_plan_from_hidden(model.hidden(batch))
        truth = torch.stack([batch[f"target_{name}"] for name in HEADS], -1)
        for h in range(8):
            exact = torch.ones_like(truth[..., h, 0], dtype=torch.bool)
            nll = 0.0
            for i, (name, out) in enumerate(zip(HEADS, logits[h])):
                target = truth[..., h, i]
                nll += F.cross_entropy(out.flatten(0, 1).float(), target.flatten()).item()
                ok = plan[..., h, i] == target; exact &= ok
                totals[f"autoregressive_acc_{name}_h{h+1}"] += ok.float().mean().item() / len(batches)
            totals[f"teacher_forced_nll_h{h+1}"] += nll / len(batches)
            totals[f"autoregressive_exact_h{h+1}"] += exact.float().mean().item() / len(batches)
    totals["autoregressive_mean_exact_h4_h8"] = float(np.mean(
        [totals[f"autoregressive_exact_h{h}"] for h in range(4, 9)]))
    return totals


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--control", type=Path, required=True); ap.add_argument("--chunk", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); args = ap.parse_args()
    control, _ = load_checkpoint(args.control, "cpu"); chunk, _ = load_checkpoint(args.chunk, "cpu")
    games = dict(np.load(args.data / "games.npz")); va = subset(games, games["val"] == 1)
    maker = Windows(args.data, va, control.stick_centers.numpy())
    batches, window_hashes = [], []
    for i in range(8):
        # chunk_4_8 means real t+h labels. The same batch object is passed to both models.
        batches.append(maker.make(np.random.default_rng(52000 + i), "chunk_4_8"))
        window_hashes.append(maker.last_identity_sha256)
    result = {"schema": "fox_chunks_common_offline_v1", "scope": "descriptive reused pilot24 validation",
              "targets": "same realized controller(t+h), h=1..8, for both checkpoints",
              "exactness": "autoregressive across physical components; no component teacher forcing",
              "nll": "teacher-forced across earlier physical components and labelled explicitly",
              "control_sha256": sha(args.control), "chunk_sha256": sha(args.chunk),
              "ordered_validation_windows_sha256": window_hashes,
              "target_count_per_horizon": len(batches) * 32 * 128,
              "metrics": {"next_control": one(control, batches), "chunk_4_8": one(chunk, batches)},
              "limits": ["pilot24 validation was reused", "not sealed test", "not game strength"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["metrics"], sort_keys=True))


if __name__ == "__main__": main()
