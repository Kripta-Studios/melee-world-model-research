"""Focused CPU validation of future opponent-action prediction.

This reads one existing ``val`` replay through the guarded E1 data loader.  It
never opens train/test, trains nothing, and reports only aggregate metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
E1 = ROOT / "pilot" / "e1"
sys.path.insert(0, str(E1))

import data as DT  # noqa: E402
import e1common as E  # noqa: E402
import train as TR  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261129)
    return parser.parse_args()


def interval(values: np.ndarray) -> list[float]:
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def clustered_difference(
    model_ok: np.ndarray,
    baseline_ok: np.ndarray,
    frame: np.ndarray,
    *,
    bootstrap: int,
    seed: int,
) -> dict:
    # Four-second temporal blocks reduce the false precision from adjacent frames.
    group = frame // 240
    groups = np.unique(group)
    by_group = [np.flatnonzero(group == value) for value in groups]
    rng = np.random.default_rng(seed)
    draws = np.empty(bootstrap, dtype=np.float64)
    for i in range(bootstrap):
        chosen = rng.integers(0, len(by_group), len(by_group))
        idx = np.concatenate([by_group[j] for j in chosen])
        draws[i] = np.mean(model_ok[idx] - baseline_ok[idx])
    return {
        "clusters_240_frames": int(len(groups)),
        "model_accuracy": float(np.mean(model_ok)),
        "persistence_accuracy": float(np.mean(baseline_ok)),
        "paired_difference": float(np.mean(model_ok - baseline_ok)),
        "cluster_bootstrap_ci95": interval(draws),
    }


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible; this validation is CPU-only")

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    if cfg.get("arm") != "w0s_direct":
        raise ValueError(f"expected w0s_direct, got {cfg.get('arm')}")
    with (args.cache / "vocab.json").open(encoding="utf-8") as stream:
        vocab = DT.Vocab(json.load(stream), device="cpu")
    ns = argparse.Namespace(**cfg)
    model = TR.build_model(
        ns,
        vocab,
        torch.zeros(12),
        torch.ones(12),
        torch.ones(12),
        torch.ones(len(ns.offsets), 12),
    )
    model.load_state_dict(ck["model"], strict=True)
    model.eval()

    arrs, games = DT.load_cache(
        str(args.cache),
        splits=("val",),
        max_games={"val": 1},
        context="research/direct_present action-change validation; val only",
    )
    block = DT.Block(arrs, games, device="cpu", keep_view=False)
    game = block.games[0]
    hist, hmax = int(cfg["hist"]), int(model.h_max)
    regime = cfg["regime"] if cfg["regime"] in ("I_full", "I_human") else "I_full"
    frames = np.arange(hist - 1, int(game["n"]) - hmax, dtype=np.int64)
    horizons = [h for h in (7, 13, 19) if h in model.offsets]
    if horizons != [7, 13, 19]:
        raise ValueError(f"checkpoint lacks preregistered horizons: {horizons}")

    collected = {h: {"pred": [], "truth": [], "current": [], "frame": []} for h in horizons}
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(frames), args.batch):
            local = frames[start : start + args.batch]
            idx = torch.as_tensor(int(game["lstart"]) + local)
            win = DT.gather(block.R, idx, -(hist - 1), 1)
            future = DT.gather(block.R, idx, 1, hmax + 1)
            u_seq = DT.ctrl_with_vis(future, regime)
            # Player 1 is treated as the future opponent. Its future controller
            # is unavailable live, so remove it at every horizon.
            u_seq[..., 1, :15] = 0
            parts = model(
                DT.apply_regime(win, regime),
                u_seq,
                block.stage[idx],
                regime == "I_human",
            )
            for h in horizons:
                j = model.offsets.index(h)
                pj = [value[:, j] for value in parts]
                row = model.heads.next_raw(
                    win[:, -1], pj, u_seq[:, h - 1, :, :14], vocab, model.dsd_h[j]
                )
                collected[h]["pred"].append(row[:, 1, E.I_ACT].cpu().numpy())
                collected[h]["truth"].append(block.R[idx + h, 1, E.I_ACT].cpu().numpy())
                collected[h]["current"].append(win[:, -1, 1, E.I_ACT].cpu().numpy())
                collected[h]["frame"].append(local)
    elapsed = time.perf_counter() - started

    metrics = {}
    for h in horizons:
        values = {key: np.concatenate(parts) for key, parts in collected[h].items()}
        model_ok = (values["pred"] == values["truth"]).astype(np.float64)
        persistence_ok = (values["current"] == values["truth"]).astype(np.float64)
        changed = values["current"] != values["truth"]
        entry = {
            "horizon": h,
            "delay_interpretation": h - 1,
            "anchors": int(len(model_ok)),
            "future_action_changed": int(np.sum(changed)),
            "future_action_changed_fraction": float(np.mean(changed)),
            "all_frames": clustered_difference(
                model_ok,
                persistence_ok,
                values["frame"],
                bootstrap=args.bootstrap,
                seed=args.seed + h,
            ),
        }
        if np.any(changed):
            entry["action_change_frames"] = clustered_difference(
                model_ok[changed],
                persistence_ok[changed],
                values["frame"][changed],
                bootstrap=args.bootstrap,
                seed=args.seed + 100 + h,
            )
        metrics[str(h)] = entry

    payload = {
        "schema": "direct_present_action_change_val.v1",
        "status": "exploratory_validation_only",
        "scope": "one existing val replay; no train/test access; CPU only; no gameplay",
        "checkpoint": {
            "path": str(args.checkpoint),
            "sha256": sha256(args.checkpoint),
            "step": int(ck["step"]),
            "arm": cfg["arm"],
        },
        "data": {
            "cache": str(args.cache),
            "vocab_sha256": sha256(args.cache / "vocab.json"),
            "split": game["split"],
            "replay_sha1": game["sha1"],
            "frames": int(game["n"]),
            "anchors": int(len(frames)),
        },
        "protocol": {
            "player_role": "p1 evaluated as opponent",
            "opponent_future_controls": "zero/UNK for all future frames",
            "baseline": "persist current opponent action",
            "horizons": horizons,
            "bootstrap": args.bootstrap,
            "bootstrap_seed": args.seed,
            "temporal_cluster_frames": 240,
        },
        "runtime": {
            "torch_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
            "elapsed_seconds": elapsed,
            "anchors_per_second": len(frames) / elapsed,
        },
        "metrics": metrics,
        "limitations": [
            "one replay is one validation unit; temporal bootstrap is not cross-game generalization",
            "this evaluates W0SDirect state-action prediction, not a learned q action model",
            "UNK is a deployment-relevant distribution shift from oracle future controls",
            "offline action accuracy does not establish closed-loop game strength",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"runtime": payload["runtime"], "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
