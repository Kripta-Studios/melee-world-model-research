"""Reproducible CUDA/CPU training and game-held-out validation for contact macros."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from .contact_policy import ContactNet, FEATURE_NAMES, MACROS, OUTCOMES
    from .sanitize_torchscript import sanitize
except ImportError:  # direct script execution
    from contact_policy import ContactNet, FEATURE_NAMES, MACROS, OUTCOMES
    from sanitize_torchscript import sanitize


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(model, x, ym, yo, previous, changed, device, batch=65536):
    pm, po = [], []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            a, b = model(torch.from_numpy(x[i:i+batch]).to(device))
            pm.append(a.argmax(1).cpu().numpy()); po.append(b.argmax(1).cpu().numpy())
    pm, po = np.concatenate(pm), np.concatenate(po)
    result = {"samples": int(len(x)), "macro_accuracy": float((pm == ym).mean()),
              "outcome_accuracy": float((po == yo).mean()),
              "repeat_macro_accuracy": float((previous == ym).mean()),
              "command_change_rate": float(changed.mean())}
    cmask = changed.astype(bool)
    result["macro_accuracy_on_command_change"] = float((pm[cmask] == ym[cmask]).mean())
    result["repeat_macro_accuracy_on_command_change"] = float((previous[cmask] == ym[cmask]).mean())
    result["macro_by_outcome"] = {
        name: {"n": int((yo == j).sum()), "accuracy": float((pm[yo == j] == ym[yo == j]).mean())}
        for j, name in enumerate(OUTCOMES) if (yo == j).any()
    }
    result["predicted_macro_counts"] = dict(zip(MACROS, np.bincount(pm, minlength=len(MACROS)).tolist()))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--max-train", type=int, default=100000,
                    help="deterministic pilot cap after extraction (0 keeps all)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    data = dict(np.load(args.samples))
    x, ym, yo = data["train_x"], data["train_macro"], data["train_outcome"]
    vx, vym, vyo = data["val_x"], data["val_macro"], data["val_outcome"]
    if args.max_train and len(x) > args.max_train:
        chosen = np.sort(np.random.default_rng(args.seed).choice(len(x), args.max_train, replace=False))
        x, ym, yo = x[chosen], ym[chosen], yo[chosen]
        train_previous, train_changed = data["train_previous_macro"][chosen], data["train_changed"][chosen]
    else:
        train_previous, train_changed = data["train_previous_macro"], data["train_changed"]
    dev = torch.device(args.device)
    model = ContactNet().to(dev)
    mean, scale = x.mean(0), x.std(0).clip(1e-3)
    model.mean.copy_(torch.from_numpy(mean).to(dev)); model.scale.copy_(torch.from_numpy(scale).to(dev))
    macro_w = len(ym) / (len(MACROS) * np.bincount(ym, minlength=len(MACROS)).clip(1))
    outcome_w = len(yo) / (len(OUTCOMES) * np.bincount(yo, minlength=len(OUTCOMES)).clip(1))
    macro_w = torch.tensor(macro_w, dtype=torch.float32, device=dev)
    outcome_w = torch.tensor(outcome_w, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    gen = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
        torch.from_numpy(x), torch.from_numpy(ym), torch.from_numpy(yo)),
        batch_size=args.batch, shuffle=True, generator=gen, num_workers=0)
    args.out.mkdir(parents=True, exist_ok=True)
    log = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train(); total = 0.0
        for bx, bm, bo in loader:
            bx, bm, bo = bx.to(dev), bm.to(dev), bo.to(dev)
            lm, lo = model(bx)
            loss = F.cross_entropy(lm, bm, weight=macro_w) + .35 * F.cross_entropy(lo, bo, weight=outcome_w)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            total += loss.detach().item() * len(bx)
        rec = {"epoch": epoch, "train_loss": total / len(x)}
        log.append(rec); print(json.dumps(rec), flush=True)
    val = metrics(model, vx, vym, vyo, data["val_previous_macro"], data["val_changed"], dev)
    train_eval = metrics(model, x, ym, yo, train_previous, train_changed, dev)
    cpu = model.eval().cpu()
    checkpoint = {"schema": "fox-contact-human-checkpoint-v1", "state_dict": cpu.state_dict(),
                  "feature_names": FEATURE_NAMES, "macros": MACROS, "outcomes": OUTCOMES,
                  "hidden": 96, "seed": args.seed}
    torch.save(checkpoint, args.out / "contact_policy.pt")
    example = torch.zeros(1, len(FEATURE_NAMES))
    traced = torch.jit.trace(cpu, example)
    torch.jit.save(traced, args.out / "contact_policy.ts")
    sanitize(args.out / "contact_policy.ts")
    result = {"schema": "fox-contact-human-train-result-v1", "contains_test": False,
              "device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
              "seed": args.seed, "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
              "max_train": args.max_train,
              "elapsed_seconds": time.time() - t0, "parameters": sum(p.numel() for p in model.parameters()),
              "samples_sha256": sha256(args.samples), "train": train_eval, "validation": val,
              "log": log}
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    abi = {"schema": "fox-contact-arena-abi-v1", "tensor": {"dtype": "float32", "shape": [1, len(FEATURE_NAMES)],
            "ordered_features": FEATURE_NAMES}, "outputs": [{"name": "macro_logits", "shape": [1, len(MACROS)]},
            {"name": "outcome_logits", "shape": [1, len(OUTCOMES)]}], "macro_enum": MACROS,
            "outcome_enum": OUTCOMES, "torchscript": "contact_policy.ts", "state_dict": "contact_policy.pt",
            "causality": "features are current/past only; outcome head is auxiliary and never fed back",
            "execution": "decode selected macro with contact_policy.decode_macro; four controller frames; mirror x toward opponent",
            "range_gate": "adapter should emit WAIT when distance > 45 game units"}
    (args.out / "abi.json").write_text(json.dumps(abi, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
