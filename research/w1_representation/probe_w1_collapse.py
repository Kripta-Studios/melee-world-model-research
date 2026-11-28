"""CPU-only, memory-bounded collapse probe for the two paid W1-L checkpoints.

The cache stays memory-mapped.  Only the 16-frame windows for one small batch
are materialized.  The two checkpoints are evaluated on the same (sha1,
frame-within-game) anchors.
"""
from __future__ import annotations

import os

# These must be set before NumPy/PyTorch load their BLAS runtimes.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E1 = REPO / "pilot" / "e1"
sys.path.insert(0, str(E1))

import data as DT  # noqa: E402
import e1common as E  # noqa: E402
import models as MD  # noqa: E402
import train as TR  # noqa: E402
import common as C  # noqa: E402


RUNS = (
    ("prereg_base", "profile_4090_w1l_prereg_base_s0"),
    ("prereg16_items", "profile_4090_w1l_prereg16_items_s0"),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_sha256(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def portable_display_path(path: Path) -> str:
    """Repository-relative when possible, otherwise an absolute diagnostic path."""
    try:
        path = path.resolve().relative_to(REPO)
    except ValueError:
        path = path.resolve()
    return str(path).replace("\\", "/")


def load_index(cache: Path) -> dict:
    with (cache / "index.json").open(encoding="utf-8") as fh:
        idx = json.load(fh)
    if idx.get("split_key") != E.SPLIT_KEY:
        raise ValueError(f"split_key inesperado: {idx.get('split_key')!r}")
    E.assert_split_allowed(idx["games"], allow_test=False, context="w1_representation_probe")
    return idx


def common_anchors(indexes: list[dict], history: int = 16, max_frames: int = 4096) -> list[dict]:
    """4,096 anchors: first >=64 eligible val games by sha1, 64 fixed frames/game."""
    maps = [{g["sha1"]: g for g in idx["games"] if g["split"] == "val"} for idx in indexes]
    common = sorted(set.intersection(*(set(m) for m in maps)))
    out = []
    for digest in common:
        games = [m[digest] for m in maps]
        if len({int(g["n"]) for g in games}) != 1 or len({int(g["stage"]) for g in games}) != 1:
            raise ValueError(f"índices incompatibles para {digest}")
        game = games[0]
        first, last = history - 1, int(game["n"]) - 2
        if last - first + 1 < 64:
            continue
        stride = (last - first) // 63
        for offset in first + stride * np.arange(64, dtype=np.int64):
            out.append(dict(sha1=digest, offset=int(offset), stage=int(game["stage"])))
            if len(out) == max_frames:
                return out
    raise ValueError(f"solo se obtuvieron {len(out)} de {max_frames} anclas comunes")


def open_arrays(cache: Path, with_items: bool) -> dict:
    arrays = {name: np.load(cache / f"{name}.npy", mmap_mode="r") for name in C.ALL_FIELDS}
    if with_items:
        arrays["projectiles"] = np.load(cache / "projectiles.npy", mmap_mode="r")
    return arrays


def batch_rows(arrays: dict, game_map: dict, anchors: list[dict], history: int, with_items: bool):
    starts = np.asarray([int(game_map[a["sha1"]]["start"]) + a["offset"] for a in anchors], np.int64)
    indices = starts[:, None] + np.arange(-(history - 1), 1, dtype=np.int64)[None]
    flat = indices.reshape(-1)
    view = {name: np.asarray(arr[flat]) for name, arr in arrays.items() if name != "projectiles"}
    rows = E.raw_rows(view).reshape(len(anchors), history, 2, E.NC)
    if with_items:
        out = np.zeros((len(anchors), history, 2, E.NC_WITH_ITEMS), np.float32)
        out[..., :E.NC] = rows
        items = np.asarray(arrays["projectiles"][flat], dtype=np.float32).reshape(
            len(anchors), history, E.ITEM_SLOTS * E.ITEM_DIM
        )
        out[:, :, 0, E.ITEM0:] = items
        out[:, :, 1, E.ITEM0:] = items
        rows = out
    stages = np.asarray([E.STAGES.index(a["stage"]) if a["stage"] in E.STAGES else 0 for a in anchors])
    return torch.from_numpy(rows), torch.from_numpy(stages).long()


def metrics(x: torch.Tensor) -> dict:
    """Same definitions as pilot/e1/probes.py, without an N x N cosine matrix."""
    x = x.detach().to(dtype=torch.float64, device="cpu")
    n, d = x.shape
    mean = x.mean(0)
    centered = x - mean
    var = centered.square().mean(0)
    energy = x.square().sum(1).mean().clamp_min(1e-30)
    f_between = (var.sum() / energy).item()
    cov = centered.T @ centered / max(n - 1, 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0)
    p = eig / eig.sum().clamp_min(1e-30)
    erank = torch.exp(-(p * torch.log(p.clamp_min(1e-30))).sum()).item()
    normalized = torch.nn.functional.normalize(x, dim=1)
    # Sum of all off-diagonal dot products, exactly, using ||sum_i u_i||^2 - N.
    mean_cos = ((normalized.sum(0).square().sum() - n) / max(n * (n - 1), 1)).item()
    vmean = var.mean().clamp_min(1e-30)
    cls = "C" if f_between < 0.05 else ("D" if f_between < 0.5 else "OK")
    return {
        "n": n,
        "d": d,
        "f_between": f_between,
        "erank": erank,
        "erank_frac": erank / d,
        "mean_cos": mean_cos,
        "var_min": var.min().item(),
        "var_median": var.median().item(),
        "var_mean": var.mean().item(),
        "frac_dead_dims": (var < 1e-6 * vmean).double().mean().item(),
        "mean_norm": mean.norm().item(),
        "class": cls,
    }


def load_model(run: Path, vocab: dict) -> tuple[torch.nn.Module, dict, dict]:
    checkpoint = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=False)
    cfg = dict(checkpoint["config"])
    if cfg.get("arm") != "w1l" or cfg.get("device") != "cuda":
        raise ValueError(f"checkpoint no esperado: arm={cfg.get('arm')} device={cfg.get('device')}")
    args = argparse.Namespace(**cfg)
    args.device = "cpu"
    state = checkpoint["model"]
    mu, sd = state["enc.feat.mu"], state["enc.feat.sd"]
    V = DT.Vocab(vocab, device="cpu")
    model = TR.build_model(args, V, mu, sd, torch.ones(12), torch.ones(len(args.offsets), 12))
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, cfg, checkpoint


@torch.inference_mode()
def evaluate(run: Path, cache: Path, index: dict, anchors: list[dict], batch: int) -> dict:
    with (cache / "vocab.json").open(encoding="utf-8") as fh:
        vocab = json.load(fh)
    model, cfg, checkpoint = load_model(run, vocab)
    with_items = cfg["enc_kind"] == "prereg16"
    arrays = open_arrays(cache, with_items)
    game_map = {g["sha1"]: g for g in index["games"]}
    hs, zs = [], []
    started = time.perf_counter()
    for pos in range(0, len(anchors), batch):
        rows, stages = batch_rows(arrays, game_map, anchors[pos:pos + batch], int(cfg["hist"]), with_items)
        blocks = MD.to_blocks(rows, int(cfg["k"]))
        enc_blocks = blocks if with_items else blocks[:, -1:]
        h, z = model.enc(enc_blocks, stages)
        # The common anchor is frame f, hence the final endpoint for both encoders.
        hs.append(h[:, -1].float().cpu())
        zs.append(z[:, -1].float().cpu())
    H, Z = torch.cat(hs), torch.cat(zs)
    result = {
        "run": run.name,
        "architecture": "prereg16_items" if with_items else "prereg_base",
        "checkpoint_step": int(checkpoint["step"]),
        "checkpoint_val_loss": float(checkpoint["val_loss"]),
        "checkpoint_sha256": sha256(run / "ckpt.pt"),
        "config_sha256": sha256(run / "config.json"),
        "H": metrics(H),
        "Z": metrics(Z),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del H, Z, hs, zs, model, arrays
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base-cache", type=Path, default=Path(r"D:\melee-data\cache\e1_v1_trval"))
    p.add_argument("--items-cache", type=Path, default=Path(r"D:\melee-data\cache\e1_v1_trval_items"))
    p.add_argument("--runs-root", type=Path, default=Path(r"D:\melee-data\runpod_cal_checkpoint"))
    p.add_argument("--output", type=Path, default=HERE / "result.json")
    p.add_argument("--anchors-output", type=Path, default=HERE / "anchors.csv")
    p.add_argument("--batch", type=int, default=64)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch < 1 or args.batch > 256:
        raise ValueError("batch debe estar entre 1 y 256 para mantener memoria acotada")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    indexes = [load_index(args.base_cache), load_index(args.items_cache)]
    anchors = common_anchors(indexes)
    for idx, (_, run_name) in zip(indexes, RUNS):
        cfg = json.loads((args.runs_root / run_name / "config.json").read_text(encoding="utf-8"))
        val_shas = {g["sha1"] for g in idx["games"] if g["split"] == "val"}
        if set(cfg["val_games"]) != val_shas:
            raise ValueError(f"{run_name}: val_games no coincide con la caché local")
    args.anchors_output.parent.mkdir(parents=True, exist_ok=True)
    with args.anchors_output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=("sha1", "offset", "stage"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(anchors)
    started = time.perf_counter()
    results = []
    for (architecture, run_name), cache, index in zip(RUNS, (args.base_cache, args.items_cache), indexes):
        row = evaluate(args.runs_root / run_name, cache, index, anchors, args.batch)
        if row["architecture"] != architecture:
            raise ValueError(f"arquitectura inesperada en {run_name}")
        results.append(row)
    payload = {
        "schema": "w1-collapse-probe-v1",
        "status": "measured",
        "method": {
            "device": "cpu",
            "threads": 1,
            "batch": args.batch,
            "cache_access": "numpy mmap; only one batch of 16-frame windows materialized",
            "anchors": "4096 common val anchors: first 64 eligible games by sha1, 64 fixed equispaced frames/game",
            "endpoint": "last encoder endpoint at common anchor frame f",
            "metrics": "pilot/e1/probes.py definitions; algebraic exact off-diagonal mean cosine",
        },
        "anchors": {
            "count": len(anchors),
            "games": len({a["sha1"] for a in anchors}),
            "sha256_canonical": canonical_json_sha256(anchors),
            "csv": portable_display_path(args.anchors_output),
            "csv_sha256": sha256(args.anchors_output),
        },
        "inputs": {
            "base_index_sha256": sha256(args.base_cache / "index.json"),
            "items_index_sha256": sha256(args.items_cache / "index.json"),
            "script_sha256": sha256(Path(__file__)),
        },
        "results": results,
        "decision": {
            "rule": "C if f_H < 0.05; D if f_H < 0.5; otherwise OK",
            "w1l_as_ablation": all(row["H"]["f_between"] >= 0.5 for row in results),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "elapsed_seconds_total": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
