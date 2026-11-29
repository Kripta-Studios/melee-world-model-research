"""Select the frozen causal transition threshold using train only."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from meleebot.model import HEADS, load
from meleebot.schema import FRAME
from meleebot.train import Windows, subset

from common import causal_paths, flatten_train_record, physical_old_pad


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--batches", type=int, default=24)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.device != "cpu":
        raise SystemExit("this experiment is deliberately CPU-only")
    meta = json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))
    if meta.get("contains_test") is not False:
        raise SystemExit("dataset must declare contains_test=false")
    games = dict(np.load(args.data_dir / "games.npz", allow_pickle=False))
    train = subset(games, games["val"] == 0)
    if len(train["val"]) == 0 or np.any(train["val"]):
        raise SystemExit("empty or contaminated train subset")
    frames = np.memmap(args.data_dir / "frames.bin", FRAME, "r")
    model, ck = load(args.checkpoint, args.device)
    centers = model.stick_centers.cpu().numpy()
    maker = Windows(str(args.data_dir), train, centers, args.batch, model.config.context, 2,
                    model.config.features, (0, 12))
    scores, gains, hashes = [], [], []
    started = time.perf_counter()
    for seed in range(1000, 1000 + args.batches):
        batch = maker.make(frames, np.random.default_rng(seed))
        batch["rank"].zero_(); batch["win"].fill_(2)
        old = physical_old_pad(batch, centers)
        device_batch = {k: v.to(args.device) for k, v in batch.items()}
        candidate, score = causal_paths(model, device_batch, old)
        s, g = flatten_train_record(old, candidate, batch, score)
        scores.append(s); gains.append(g)
        digest = hashlib.sha256()
        for name in HEADS: digest.update(batch[name].numpy().tobytes())
        hashes.append(digest.hexdigest())
        print(f"train batch {seed - 999}/{args.batches}: transitions={len(s)}", flush=True)
    score = np.concatenate(scores); gain = np.concatenate(gains)
    order = np.argsort(score, kind="stable")[::-1]
    sorted_score, cumulative = score[order], np.cumsum(gain[order], dtype=np.int64)
    boundaries = np.r_[np.flatnonzero(sorted_score[:-1] != sorted_score[1:]), len(sorted_score) - 1]
    values = cumulative[boundaries]
    best_gain = max(0, int(values.max(initial=0)))
    if best_gain > 0:
        eligible = boundaries[values == best_gain]
        # Largest threshold among accuracy ties is the most conservative rule.
        index = int(eligible[np.argmax(sorted_score[eligible])])
        tau = float(sorted_score[index])
        accepted = int(index + 1)
    else:
        tau, accepted = float("inf"), 0
    elapsed = time.perf_counter() - started
    adapter = {
        "schema": "own-fox-causal-persistence-adapter-v1",
        "formula": "switch iff candidate!=old and logp_bc(candidate_path)-logp_bc(old_path)>=tau",
        "tau": tau,
        "fit_scope": "train_only",
        "fit_seeds": list(range(1000, 1000 + args.batches)),
        "fit_target_sha256": hashes,
        "fit_transition_candidates": int(len(score)),
        "fit_accepted": accepted,
        "fit_net_correct_gain": best_gain,
        "fit_seconds_cpu": round(elapsed, 3),
        # Keep exported evidence portable and free of workstation/user paths.
        "checkpoint": args.checkpoint.as_posix(),
        "checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_step": ck.get("step"),
        "contains_test": False,
        "validation_seen": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(adapter, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(adapter))


if __name__ == "__main__":
    main()

