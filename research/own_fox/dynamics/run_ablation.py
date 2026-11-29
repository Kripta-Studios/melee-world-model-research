"""Cheap paired BC vs action-conditioned auxiliary-dynamics ablation.

This intentionally reads only the train/val E1 cache named on the command line.
Future frame values are constructed as labels and are never concatenated to x.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


STATE_FIELDS = (
    "pos_x", "pos_y", "vel_air_x_self", "vel_ground_x_self", "vel_x_attack",
    "vel_y_attack", "vel_y_self", "percent", "shield", "action_frame",
    "hitlag_left", "hitstun_left", "action", "facing", "airborne",
    "jumps_left", "stocks", "hurtbox",
)
CONTROLLER_FIELDS = ("joy_x", "joy_y", "cstick_x", "cstick_y", "trig_l", "trig_r")
DYN_FIELDS = STATE_FIELDS[:12]
BUTTON_BITS = 12


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_hash(module: nn.Module, prefixes=("trunk.", "policy.")) -> str:
    h = hashlib.sha256()
    for name, value in module.state_dict().items():
        if name.startswith(prefixes):
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def controller(arrays: dict[str, np.ndarray], idx: np.ndarray, player: np.ndarray) -> np.ndarray:
    vals = []
    for name in CONTROLLER_FIELDS:
        x = np.asarray(arrays[name][idx, player], dtype=np.float32)
        vals.append(x / (127.0 if name.startswith(("joy", "cstick")) else 255.0))
    mask = np.asarray(arrays["buttons_phys"][idx, player], dtype=np.uint16)
    vals.extend(((mask >> bit) & 1).astype(np.float32) for bit in range(BUTTON_BITS))
    return np.stack(vals, axis=1)


def raw_state(arrays: dict[str, np.ndarray], idx: np.ndarray, player: np.ndarray) -> np.ndarray:
    return np.stack([np.asarray(arrays[k][idx, player], dtype=np.float32) for k in STATE_FIELDS], axis=1)


def sample_indices(games: list[dict], split: str, n_games: int, stride: int) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    chosen = [g for g in games if g["split"] == split][:n_games]
    rows, players = [], []
    for game in chosen:
        # t+1 remains inside the exact same game.
        t = np.arange(int(game["start"]), int(game["start"]) + int(game["n"]) - 1, stride, dtype=np.int64)
        rows.append(np.repeat(t, 2))
        players.append(np.tile(np.array([0, 1], np.int64), len(t)))
    return np.concatenate(rows), np.concatenate(players), chosen


def finite_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(x, axis=0, dtype=np.float64).astype(np.float32)
    std = np.nanstd(x, axis=0, dtype=np.float64).astype(np.float32)
    return mean, np.maximum(std, 1e-4)


def build(cache: Path, train_games: int, val_games: int, stride: int, val_limit: int):
    index_path = cache / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("contains_test") or set(index.get("splits", [])) != {"train", "val"}:
        raise SystemExit("refusing cache: it is not explicitly train/val-only")
    if any(g.get("split") not in {"train", "val"} for g in index["games"]):
        raise SystemExit("refusing cache: non-train/val game found")
    arrays = {k: np.load(cache / f"{k}.npy", mmap_mode="r")
              for k in set(STATE_FIELDS + CONTROLLER_FIELDS + ("buttons_phys",))}
    ti, tp, tg = sample_indices(index["games"], "train", train_games, stride)
    vi, vp, vg = sample_indices(index["games"], "val", val_games, stride)
    if val_limit:
        vi, vp = vi[:val_limit], vp[:val_limit]

    def raw(i, p):
        own, opp = raw_state(arrays, i, p), raw_state(arrays, i, 1 - p)
        ctl = controller(arrays, i, p)
        x = np.concatenate([own, opp, ctl], axis=1)
        policy_y = controller(arrays, i + 1, p)
        dyn_y = raw_state(arrays, i + 1, p)[:, :len(DYN_FIELDS)] - own[:, :len(DYN_FIELDS)]
        return x, ctl, policy_y, dyn_y

    tx, tc, ty, td = raw(ti, tp)
    vx, vc, vy, vd = raw(vi, vp)
    xm, xs = finite_stats(tx)
    dm, ds = finite_stats(td)
    tx, vx = np.nan_to_num((tx - xm) / xs), np.nan_to_num((vx - xm) / xs)
    td, vd = np.nan_to_num((td - dm) / ds), np.nan_to_num((vd - dm) / ds)
    packs = [torch.from_numpy(a.astype(np.float32, copy=False))
             for a in (tx, tc, ty, td, vx, vc, vy, vd)]
    provenance = {
        "cache_id": cache.name, "index": "index.json", "index_sha256": sha256(index_path),
        "contains_test": False, "stride": stride,
        "train_samples": len(ti), "val_samples": len(vi),
        "train_games": [{"sha1": g["sha1"], "start": g["start"], "n": g["n"]} for g in tg],
        "val_games": [{"sha1": g["sha1"], "start": g["start"], "n": g["n"]} for g in vg],
        "input_dim": tx.shape[1], "policy_dim": ty.shape[1], "dynamics_dim": td.shape[1],
        "future_values_are_loss_targets_only": True,
    }
    return packs, provenance


class AblationModel(nn.Module):
    def __init__(self, input_dim: int, dynamics_dim: int, auxiliary: bool):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(input_dim, 96), nn.GELU(), nn.Linear(96, 96), nn.GELU())
        self.policy = nn.Linear(96, 6 + BUTTON_BITS)
        self.auxiliary = auxiliary
        if auxiliary:
            self.dynamics = nn.Sequential(nn.Linear(96 + 6 + BUTTON_BITS, 96), nn.GELU(),
                                          nn.Linear(96, dynamics_dim))

    def forward(self, x: torch.Tensor, action_t: torch.Tensor):
        z = self.trunk(x)
        policy = self.policy(z)
        dynamics = self.dynamics(torch.cat([z, action_t], dim=-1)) if self.auxiliary else None
        return policy, dynamics


def bc_parts(logits: torch.Tensor, target: torch.Tensor):
    analog = F.mse_loss(torch.tanh(logits[:, :6]), target[:, :6])
    buttons = F.binary_cross_entropy_with_logits(logits[:, 6:], target[:, 6:])
    return analog + buttons, analog, buttons


@torch.no_grad()
def evaluate(model, x, action_t, y, dyn_y):
    model.eval()
    policy, dynamics = model(x, action_t)
    loss, analog, buttons = bc_parts(policy, y)
    return {
        "bc_loss": float(loss), "analog_mse": float(analog), "button_bce": float(buttons),
        "analog_mae": float((torch.tanh(policy[:, :6]) - y[:, :6]).abs().mean()),
        "button_bit_accuracy": float(((policy[:, 6:] >= 0) == (y[:, 6:] >= .5)).float().mean()),
        "dynamics_mse": None if dynamics is None else float(F.mse_loss(dynamics, dyn_y)),
    }


def train_arm(base: AblationModel, auxiliary: bool, batches: torch.Tensor, data, steps: int, lr: float):
    tx, tc, ty, td, vx, vc, vy, vd = data
    if auxiliary:
        torch.manual_seed(1_000_003)  # auxiliary-only initialization; shared tensors are overwritten below
        model = AblationModel(tx.shape[1], td.shape[1], True)
        model.load_state_dict(base.state_dict(), strict=False)
    else:
        model = copy.deepcopy(base)
    shared_hash = tensor_hash(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    curve = []
    model.train()
    for step, ids in enumerate(batches, 1):
        policy, dynamics = model(tx[ids], tc[ids])
        bc, analog, buttons = bc_parts(policy, ty[ids])
        dyn = F.mse_loss(dynamics, td[ids]) if auxiliary else torch.zeros(())
        total = bc + .25 * dyn
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        if step in {1, 40, 80, 120, steps}:
            curve.append({"step": step, "total": float(total.detach()), "bc": float(bc.detach()),
                          "analog": float(analog.detach()), "buttons": float(buttons.detach()),
                          "dynamics": None if not auxiliary else float(dyn.detach())})
    return model, shared_hash, curve, evaluate(model, vx, vc, vy, vd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="D:/melee-data/cache/e1_v1_trval")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--train-games", type=int, default=8)
    ap.add_argument("--val-games", type=int, default=2)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--val-limit", type=int, default=4096)
    args = ap.parse_args()
    if torch.cuda.is_initialized():
        raise SystemExit("CUDA was initialized; this pilot is CPU-only")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data, provenance = build(Path(args.cache), args.train_games, args.val_games, args.stride, args.val_limit)
    tx, _, _, td, *_ = data
    started = time.time()
    runs = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        base = AblationModel(tx.shape[1], td.shape[1], False)
        generator = torch.Generator().manual_seed(100_000 + seed)
        batches = torch.randint(len(tx), (args.steps, args.batch), generator=generator)
        batch_hash = hashlib.sha256(batches.numpy().tobytes()).hexdigest()
        bc_model, bc_hash, bc_curve, bc_eval = train_arm(base, False, batches, data, args.steps, args.lr)
        aux_model, aux_hash, aux_curve, aux_eval = train_arm(base, True, batches, data, args.steps, args.lr)
        if bc_hash != aux_hash:
            raise RuntimeError("paired shared initialization mismatch")
        runs.append({"seed": seed, "shared_init_sha256": bc_hash,
                     "shared_initialization_equal": True,
                     "shared_minibatch_indices_sha256": batch_hash,
                     "shared_minibatch_sequence_equal": True,
                     "bc": {"curve": bc_curve, "validation": bc_eval},
                     "bc_aux": {"curve": aux_curve, "validation": aux_eval},
                     "paired_bc_loss_delta_aux_minus_bc": aux_eval["bc_loss"] - bc_eval["bc_loss"]})
        del bc_model, aux_model

    def mean(arm, key):
        return float(np.mean([r[arm]["validation"][key] for r in runs]))
    bc_mean, aux_mean = mean("bc", "bc_loss"), mean("bc_aux", "bc_loss")
    improvements = sum(r["paired_bc_loss_delta_aux_minus_bc"] < 0 for r in runs)
    decision = (aux_mean <= .99 * bc_mean and improvements >= 2
                and mean("bc_aux", "analog_mse") <= mean("bc", "analog_mse")
                and mean("bc_aux", "button_bce") <= mean("bc", "button_bce"))
    script = Path(__file__).resolve()
    prereg = script.with_name("PREREG.md")
    result = {
        "schema": "own-fox-e1-aux-ablation-v1", "device": "cpu", "torch": torch.__version__,
        "elapsed_seconds": time.time() - started,
        "parameters": {k: v for k, v in vars(args).items() if k not in {"cache", "out"}}
                      | {"cache_id": Path(args.cache).name},
        "seeds": [0, 1, 2], "aux_weight": .25,
        "code": {"script": "research/own_fox/dynamics/run_ablation.py", "script_sha256": sha256(script),
                 "prereg": "research/own_fox/dynamics/PREREG.md", "prereg_sha256": sha256(prereg)},
        "data": provenance, "runs": runs,
        "summary": {
            "mean_bc_loss": bc_mean, "mean_bc_aux_loss": aux_mean,
            "relative_change_aux_vs_bc": aux_mean / bc_mean - 1,
            "improved_seeds": improvements,
            "mean_components": {arm: {key: mean(arm, key) for key in ("analog_mse", "button_bce")}
                                for arm in ("bc", "bc_aux")},
            "preregistered_expand_rule_passed": bool(decision),
            "interpretation_scope": "offline train/validation diagnostic only; no gameplay claim",
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
