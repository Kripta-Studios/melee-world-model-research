"""One-shot fixed-panel comparison after train-only adapter freeze."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from meleebot.model import HEADS, load
from meleebot.schema import FRAME
from meleebot.train import Windows, subset

from common import causal_paths, choose, joint_equal, physical_old_pad, target_hash


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("adapter", type=Path)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"one-shot output already exists: {args.out}")
    if args.device != "cpu": raise SystemExit("evaluation is deliberately CPU-only")
    adapter = json.loads(args.adapter.read_text(encoding="utf-8"))
    if adapter.get("fit_scope") != "train_only" or adapter.get("validation_seen") is not False:
        raise SystemExit("adapter provenance is not train-only/frozen")
    meta = json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))
    if meta.get("contains_test") is not False or meta.get("validation_replays") != 24:
        raise SystemExit("expected the fixed test-free pilot24 view")
    games = dict(np.load(args.data_dir / "games.npz", allow_pickle=False))
    val = subset(games, games["val"] == 1)
    frames = np.memmap(args.data_dir / "frames.bin", FRAME, "r")
    model, ck = load(args.checkpoint, args.device); centers = model.stick_centers.cpu().numpy()
    maker = Windows(str(args.data_dir), val, centers, args.batch, model.config.context, 2,
                    model.config.features, (0, 12))
    names = ("persistence", "bc_causal", "bc_teacher_forced", "adapter")
    stats = {n: {"correct": 0, "changed_correct": 0, "predicted_changes": 0,
                 "heads": {h: 0 for h in HEADS}} for n in names}
    total = changed_n = 0; hashes = []; infer_seconds = 0.; selector_ns = []
    tau = float(adapter["tau"])
    for seed in range(args.batches):
        batch = maker.make(frames, np.random.default_rng(seed)); batch["rank"].zero_(); batch["win"].fill_(2)
        hashes.append(target_hash(batch)); old = physical_old_pad(batch, centers)
        device_batch = {k: v.to(args.device) for k, v in batch.items()}
        start = time.perf_counter(); causal, score = causal_paths(model, device_batch, old)
        teacher_logits = model(device_batch); infer_seconds += time.perf_counter() - start
        teacher = {h: x.argmax(-1) for h, x in zip(HEADS, teacher_logits)}
        start_ns = time.perf_counter_ns(); adapted, switch = choose(old, causal, score, tau)
        selector_ns.append((time.perf_counter_ns() - start_ns) / score.numel())
        methods = {"persistence": old, "bc_causal": causal, "bc_teacher_forced": teacher, "adapter": adapted}
        target = {h: batch[h] for h in HEADS}; changed = ~joint_equal(old, target)
        total += changed.numel(); changed_n += changed.sum().item()
        for name, pred in methods.items():
            ok = joint_equal(pred, target); stats[name]["correct"] += ok.sum().item()
            stats[name]["changed_correct"] += (ok & changed.to(ok.device)).sum().item()
            stats[name]["predicted_changes"] += (~joint_equal(pred, old)).sum().item()
            for h in HEADS: stats[name]["heads"][h] += (pred[h].cpu() == target[h]).sum().item()
        print(f"validation batch {seed + 1}/{args.batches}", flush=True)
    result_methods = {}
    for name, rec in stats.items():
        result_methods[name] = {
            "joint_accuracy": rec["correct"] / total,
            "changed_target_accuracy": rec["changed_correct"] / changed_n,
            "predicted_transition_rate": rec["predicted_changes"] / total,
            "correct": rec["correct"],
            "changed_correct": rec["changed_correct"],
            "head_accuracy": {h: rec["heads"][h] / total for h in HEADS},
        }
    improved = result_methods["adapter"]["joint_accuracy"] > result_methods["persistence"]["joint_accuracy"]
    result = {
        "schema": "own-fox-causal-persistence-eval-v1", "one_shot": True,
        "panel": "fixed_pilot24", "batch_seeds": list(range(args.batches)), "target_sha256": hashes,
        "samples": total, "changed_target_n": changed_n, "tau": tau, "methods": result_methods,
        "adapter_beats_persistence": improved,
        "latency": {"device": "cpu", "model_two_path_and_teacher_seconds": infer_seconds,
                    "samples_per_second": total / infer_seconds,
                    "selector_ns_per_sample_median": float(np.median(selector_ns))},
        "sizes_bytes": {"checkpoint": args.checkpoint.stat().st_size, "adapter": args.adapter.stat().st_size},
        "deployability": "causal and compatible with Policy.step after exposing head logits; no Faynt call",
        "checkpoint_step": ck.get("step"), "contains_test": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result))


if __name__ == "__main__": main()

