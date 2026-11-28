"""Causal Fox displacement comparison on deterministic melee-sim traces."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


def summarize_errors(model, last, target):
    model = np.asarray(model, np.float64)
    last = np.asarray(last, np.float64)
    target = np.asarray(target, np.float64)
    if model.shape != target.shape or last.shape != target.shape or target.ndim != 2 or target.shape[1] != 2:
        raise ValueError("model, last y target deben tener shape [N, 2]")
    scalar = max(target.size, 1)
    rmse = lambda x: float(np.sqrt(np.square(x).sum() / scalar))  # noqa: E731
    return {
        "anchors": int(len(target)),
        "model_rmse": rmse(model - target),
        "last_displacement_rmse": rmse(last - target),
        "zero_rmse": rmse(target),
    }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fox_slot(frame, source_player: int = 1):
    slots = frame["slots"]
    found = slots[(slots["present"] != 0) & (slots["source_player"] == source_player)]
    if len(found) != 1:
        raise RuntimeError(f"se esperaba un Fox source_player={source_player}, hay {len(found)}")
    return found[0]


def values(slot, control) -> dict:
    return {
        "pos_x": float(slot["pos_x"]), "pos_y": float(slot["pos_y"]),
        "facing": 1.0 if slot["facing"] else -1.0,
        "airborne": 0.0 if slot["on_ground"] else 1.0,
        "joy_x": (float(control["main_stick_x"]) - 0.5) * 160.0,
        "joy_y": (float(control["main_stick_y"]) - 0.5) * 160.0,
        "action": int(slot["action_id"]),
    }


def scripted_controls(action, tick: int) -> None:
    """Fixed, non-adaptive movement/attack sequence for both players."""
    action["buttons"] = 0
    action["main_stick_x"] = 1.0 if (tick // 90) % 2 == 0 else 0.0
    action["main_stick_y"] = 0.5
    action["c_stick_x"] = 0.5
    action["c_stick_y"] = 0.5
    action["shoulder"] = 0.0
    action["buttons"]["A"] = (tick % 45) < 2
    action["buttons"]["X"] = (tick % 180) < 2


def run_trace(msl, predictor_cls, weights: Path, batch: int, steps: int, seed: int) -> dict:
    configs = [msl.MatchConfig(
        stage=tuple(msl.Stage)[i % 6], seed=seed + i,
        players=(msl.PlayerConfig(msl.Character.FOX), msl.PlayerConfig(msl.Character.FOX)),
    ) for i in range(batch)]
    predictor = predictor_cls(weights)
    predictions, baselines, targets = [], [], []
    digest = hashlib.sha256()
    previous = [None] * batch
    started = time.perf_counter()
    with msl.EnvBatch(batch_size=batch, length=128) as env:
        env.configure_matches(configs)
        env.reset_all()
        for tick in range(steps):
            if env.t == env.length:
                env.reset_cursor()
            action = env.controller_action_view[env.t]["players"]
            scripted_controls(action, tick)
            current = env.current_frame.copy()
            pred, last = [], []
            for lane in range(batch):
                slot = fox_slot(current[lane])
                pos = np.array((slot["pos_x"], slot["pos_y"]), np.float64)
                prior = previous[lane]
                jump = prior is not None and np.any(np.abs(pos - prior) > 20.0)
                last.append(np.zeros(2) if prior is None or jump else pos - prior)
                pred.append(predictor.predict_values(values(slot, action[lane, 1]), stream_id=lane))
                previous[lane] = pos
            env.step()
            nxt = env.current_frame.copy()
            for lane in range(batch):
                cur = fox_slot(current[lane])
                fut = fox_slot(nxt[lane])
                targets.append((float(fut["pos_x"] - cur["pos_x"]), float(fut["pos_y"] - cur["pos_y"])))
            predictions.extend(pred)
            baselines.extend(last)
            digest.update(nxt.tobytes())
    scored = summarize_errors(np.asarray(predictions), np.asarray(baselines), np.asarray(targets))
    return scored | {
        "trace_sha256": digest.hexdigest(),
        "simulated_frames": batch * steps,
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--predictor-module", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=10000)
    args = ap.parse_args()
    import os
    os.environ["MSL_CORE_LIBRARY"] = str(args.core.resolve())
    os.environ["MSL_DATA_DIR"] = str(args.data.resolve())
    sys.path.insert(0, str(args.predictor_module.resolve().parent))
    sys.path.insert(0, str(args.core.resolve().parents[3]))
    import melee_sim as msl
    from fox_displacement import FoxDisplacementPredictor
    first = run_trace(msl, FoxDisplacementPredictor, args.weights, args.batch, args.steps, args.seed)
    second = run_trace(msl, FoxDisplacementPredictor, args.weights, args.batch, args.steps, args.seed)
    stable = {k: v for k, v in first.items() if k != "elapsed_seconds"}
    stable2 = {k: v for k, v in second.items() if k != "elapsed_seconds"}
    if stable != stable2:
        raise RuntimeError("la reproducción con las mismas semillas no coincide")
    result = {
        "schema": "mac-fox-causal-comparison-v1",
        "device": "cpu",
        "batch": args.batch, "steps": args.steps, "seed_first": args.seed,
        "weights_sha256": sha256(args.weights), "core_sha256": sha256(args.core),
        "comparison": first,
        "reproduced_exactly": True,
        "repeat_elapsed_seconds": second["elapsed_seconds"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
