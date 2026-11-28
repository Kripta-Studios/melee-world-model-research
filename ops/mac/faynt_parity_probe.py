"""Emit deterministic teacher-forced Faynt logits and controller packs for one device."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    started = time.monotonic()
    model = AutoModel.from_pretrained(args.weights, trust_remote_code=True).eval().to(device)
    load_seconds = time.monotonic() - started

    batch, length = 4, 8
    fixture = model.example_inputs(batch, length, device=device)
    game, current = fixture["game_state_t"], fixture["controller_t"]
    target = model.example_inputs(batch, length, device=device)["controller_t"]
    # Fixed, non-neutral state and target values; no RNG participates.
    game.p0.x.copy_(torch.linspace(-30, 5, batch * length, device=device).reshape(batch, length))
    game.p1.x.copy_(torch.linspace(30, -5, batch * length, device=device).reshape(batch, length))
    game.p0.percent.copy_(torch.arange(batch * length, device=device).reshape(batch, length) % 120)
    game.p1.action.copy_(14 + torch.arange(batch * length, device=device).reshape(batch, length) % 12)
    current.main_stick.x.copy_(torch.linspace(0.1, 0.9, batch * length, device=device).reshape(batch, length))
    target.main_stick.x.copy_(torch.linspace(0.9, 0.1, batch * length, device=device).reshape(batch, length))
    target.main_stick.y.copy_(torch.linspace(0.2, 0.8, batch * length, device=device).reshape(batch, length))
    target.buttons.A[:, ::2] = True
    target.buttons.B[:, 1::2] = True

    with torch.inference_mode():
        started = time.monotonic()
        out = model(
            game_state_t=game,
            controller_t=current,
            controller_t_plus_1=target,
            padding_mask=torch.ones(batch, length, dtype=torch.bool, device=device),
        )
        if args.device == "mps":
            torch.mps.synchronize()
        inference_seconds = time.monotonic() - started
    arrays = {f"logits_{key}": value.float().cpu().numpy() for key, value in out.logits.items()}
    arrays["packs"] = out.controller.as_packed_tensor().float().cpu().numpy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **arrays)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(json.dumps({
        "device": args.device,
        "torch": torch.__version__,
        "batch": batch,
        "sequence": length,
        "load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "npz_sha256": digest,
        "shapes": {key: list(value.shape) for key, value in arrays.items()},
    }, sort_keys=True))


if __name__ == "__main__":
    main()
