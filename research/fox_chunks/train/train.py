#!/usr/bin/env python3
"""Run one preregistered matched MPS arm; no checkpoint selection."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from meleebot import features as fe
from meleebot.model import Config, HEADS
from meleebot.schema import FRAME

from model import ChunkPolicy, load_checkpoint, save_checkpoint

EXPECTED = {"meta.json": "1d81dc5a21810e671a38bfb8940cb92b296fb073b27b42d94fcbb3703ae2692d",
            "games.npz": "daee08e85798db8379091bde8c0d432d1ccba7808b51f79fea884cf50c357c69",
            "frames.bin": "1183b9d8ce5a78ead9334801823ec12da453d75a796c493990551f5499d151d3"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def state_digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        a = value.detach().cpu().contiguous().numpy()
        h.update(name.encode()); h.update(str(a.dtype).encode())
        h.update(np.asarray(a.shape, np.int64).tobytes()); h.update(a.tobytes())
    return h.hexdigest()


def subset(games, mask):
    return {k: v[mask] for k, v in games.items()}


class Windows:
    def __init__(self, root, games, centers, batch=32, context=128, horizons=8):
        self.root, self.g, self.centers = Path(root), games, centers
        self.batch, self.context, self.horizons = batch, context, horizons
        self.starts = np.maximum(games["length"] - context - horizons, 0)
        self.cum = np.cumsum(self.starts)
        self.frames = np.memmap(self.root / "frames.bin", FRAME, "r")

    def make(self, rng, arm):
        B, T, H = self.batch, self.context, self.horizons
        pick = rng.integers(0, int(self.cum[-1]), B)
        gi = np.searchsorted(self.cum, pick, side="right")
        within = pick - np.concatenate([[0], self.cum])[gi]
        identity = np.stack([gi.astype(np.int64), within.astype(np.int64)], -1)
        self.last_identity_sha256 = hashlib.sha256(identity.tobytes()).hexdigest()
        num = np.empty((B, T, fe.NUM), np.float32)
        actions = np.empty((B, T, 2), np.int64)
        targets = {name: np.empty((B, T, H), np.int64) for name in HEADS}
        for i, j in enumerate(gi):
            off, start = int(self.g["offset"][j]), int(within[i])
            game = np.asarray(self.frames[off + start:off + start + T + H])
            parts = fe.frame_parts(game, "v1")
            num[i], actions[i] = fe.assemble(parts, np.arange(T), 0)
            pads = np.stack([game["me_pad"][np.arange(T) + h] for h in range(1, H + 1)], 1)
            encoded = fe.targets(pads, self.centers)
            for name, value in zip(HEADS, encoded):
                targets[name][i] = value
        if arm == "next_control":
            for name in HEADS:
                targets[name] = np.repeat(targets[name][..., :1], H, axis=-1)
        batch = {"num": num, "actions": actions, "delay": np.zeros(B, np.int64),
                 "rank": np.zeros(B, np.int64), "win": np.full(B, 2, np.int64)}
        for key in ("me_char", "opp_char"):
            batch[key] = self.g[key][gi]
        batch["stage"] = np.asarray([fe.STAGE_INDEX[int(x)] for x in self.g["stage"][gi]])
        batch.update({f"target_{k}": v for k, v in targets.items()})
        return {k: torch.from_numpy(np.asarray(v)) for k, v in batch.items()}


def losses(model, batch):
    logits = model(batch); total = 0.0
    per_h = []
    for h, horizon_logits in enumerate(logits):
        parts = [F.cross_entropy(x.flatten(0, 1).float(), batch[f"target_{name}"][..., h].flatten())
                 for name, x in zip(HEADS, horizon_logits)]
        per_h.append(sum(parts)); total = total + sum(parts)
    return total / model.horizons, per_h


@torch.inference_mode()
def evaluate(model, batches, device):
    model.eval(); sums = {f"nll_h{h}": 0.0 for h in range(1, 9)}
    sums.update({f"exact_h{h}": 0.0 for h in range(1, 9)})
    for name in HEADS:
        sums.update({f"acc_{name}_h{h}": 0.0 for h in range(1, 9)})
    for raw in batches:
        b = {k: v.to(device) for k, v in raw.items()}; logits = model(b)
        for h, hs in enumerate(logits, 1):
            exact = torch.ones_like(b["target_shoulder"][..., h - 1], dtype=torch.bool)
            nll = 0.0
            for name, out in zip(HEADS, hs):
                target = b[f"target_{name}"][..., h - 1]
                nll += F.cross_entropy(out.flatten(0, 1).float(), target.flatten()).item()
                ok = out.argmax(-1) == target; exact &= ok
                sums[f"acc_{name}_h{h}"] += ok.float().mean().item() / len(batches)
            sums[f"nll_h{h}"] += nll / len(batches)
            sums[f"exact_h{h}"] += exact.float().mean().item() / len(batches)
    sums["mean_exact_h4_h8"] = float(np.mean([sums[f"exact_h{h}"] for h in range(4, 9)]))
    model.train(); return sums


def prepare_initial(data, out):
    games = dict(np.load(data / "games.npz")); train = subset(games, games["val"] == 0)
    frames = np.memmap(data / "frames.bin", FRAME, "r")
    rng = np.random.default_rng(20261129); lengths = train["length"].astype(np.int64); cum = np.cumsum(lengths)
    picks = np.sort(rng.choice(int(cum[-1]), 200_000, replace=False)); row = np.searchsorted(cum, picks, side="right")
    prev = np.concatenate([[0], cum[:-1]]); idx = train["offset"][row] + picks - prev[row]
    sample = np.asarray(frames[np.sort(idx)]); num, _ = fe.assemble(fe.frame_parts(sample, "v1"), np.arange(len(sample)), 0)
    torch.manual_seed(20261129)
    model = ChunkPolicy(Config(layers=4, width=128, heads=4, context=128, dropout=.1,
                               n_stick=40, pos="rope", features="v1"))
    model.trunk_model.num_mean.copy_(torch.from_numpy(num.mean(0)))
    model.trunk_model.num_std.copy_(torch.from_numpy(np.maximum(num.std(0), 1e-3)))
    model.trunk_model.stick_centers.copy_(torch.from_numpy(fe.kmeans_stick(sample["me_pad"], 40, seed=20261129)))
    extra = {"arm": "untrained_matched_initialization", "seed": 20261129, "random_init": True,
             "normalization_split": "train", "normalization_samples": 200000,
             "initial_state_sha256": state_digest(model), "contains_test": False}
    save_checkpoint(out, model, extra); return model, extra


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("arm", choices=["prepare", "next_control", "chunk_4_8"])
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--initial", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); args = ap.parse_args()
    meta = json.loads((args.data / "meta.json").read_text())
    if meta.get("contains_test") is not False or (meta.get("train_perspectives"), meta.get("validation_perspectives")) != (4398, 48):
        raise SystemExit("dataset scope mismatch")
    if not torch.backends.mps.is_available(): raise SystemExit("MPS unavailable")
    for name, expected in EXPECTED.items():
        if sha(args.data / name) != expected: raise SystemExit(f"data hash mismatch: {name}")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.arm == "prepare":
        model, extra = prepare_initial(args.data, args.initial)
        rec = {"schema": "fox_chunks_initial_v1", "checkpoint_sha256": sha(args.initial),
               "parameters": sum(p.numel() for p in model.parameters()), "config": asdict(model.config), **extra}
        (args.out / "initial.json").write_text(json.dumps(rec, indent=2) + "\n"); print(json.dumps(rec)); return
    model, initial = load_checkpoint(args.initial, "cpu"); initial_digest = state_digest(model)
    if initial_digest != initial["initial_state_sha256"]: raise SystemExit("initial state mismatch")
    torch.manual_seed(20261129)
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"): torch.mps.manual_seed(20261129)
    device = "mps"; model.to(device).train(); torch.set_float32_matmul_precision("high")
    games = dict(np.load(args.data / "games.npz")); tr = subset(games, games["val"] == 0); va = subset(games, games["val"] == 1)
    maker = Windows(args.data, tr, model.stick_centers.cpu().numpy())
    val_maker = Windows(args.data, va, model.stick_centers.cpu().numpy())
    val_batches, val_window_sha256 = [], []
    for i in range(8):
        val_batches.append(val_maker.make(np.random.default_rng(52000 + i), args.arm))
        val_window_sha256.append(val_maker.last_identity_sha256)
    rng = np.random.default_rng(20261129)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, betas=(.9, .95), weight_decay=.05, foreach=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: .1 + .9 * .5 * (1 + math.cos(math.pi * min(1, s / 1000))))
    log = (args.out / "log.jsonl").open("w"); started = time.time(); seen = 0; final_eval = None
    ordered_windows = hashlib.sha256()
    for step in range(1, 1001):
        raw = maker.make(rng, args.arm); ordered_windows.update(bytes.fromhex(maker.last_identity_sha256))
        b = {k: v.to(device) for k, v in raw.items()}
        opt.zero_grad(set_to_none=True); loss, _ = losses(model, b)
        if not torch.isfinite(loss): raise RuntimeError("non-finite loss")
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); seen += 32 * 128
        if step % 100 == 0:
            rec = {"step": step, "loss": loss.item(), "lr": sched.get_last_lr()[0],
                   "sampled_tokens": seen, "minutes": (time.time() - started) / 60}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
    final_eval = evaluate(model, val_batches, device)
    extra = {"arm": args.arm, "seed": 20261129, "random_init": True,
             "initial_checkpoint_sha256": sha(args.initial), "initial_state_sha256": initial_digest,
             "steps": 1000, "sampled_tokens": seen, "contains_test": False, "validation": final_eval}
    checkpoint = args.out / "final.pt"; save_checkpoint(checkpoint, model, extra)
    run = {"schema": "fox_chunks_train_run_v1", **extra, "checkpoint_sha256": sha(checkpoint),
           "parameters": sum(p.numel() for p in model.parameters()), "batch": 32, "context": 128,
           "horizons": 8, "device": "mps", "precision": "fp32", "minutes": (time.time() - started) / 60,
           "ordered_train_windows_sha256": ordered_windows.hexdigest(),
           "ordered_validation_windows_sha256": val_window_sha256,
           "target_count_per_horizon": 8 * 32 * 128,
           "optimizer": {"name": "AdamW", "lr": 0.0005, "betas": [0.9, 0.95], "weight_decay": 0.05, "foreach": False},
           "scheduler": {"name": "cosine_to_0.1", "steps": 1000},
           "runtime": {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__},
           "data_sha256": EXPECTED}
    (args.out / "run.json").write_text(json.dumps(run, indent=2, sort_keys=True) + "\n"); print(json.dumps(run), flush=True)


if __name__ == "__main__": main()
