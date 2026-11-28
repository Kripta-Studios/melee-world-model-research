"""Offline hard gate for the causal W0 h=1 Faynt adapter.

Reads one guarded validation replay, never launches the simulator, and never
permits the retired/independent test split.  The optional Faynt leg exercises
the real released policy on CPU with two independently constructed inputs.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E1 = ROOT / "pilot" / "e1"
IMPORT_PATHS = (HERE, ROOT, E1)
for path in IMPORT_PATHS:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import w0_adapter as W

EXPECTED_CHECKPOINT_SHA256 = "f49ebf6cc19a881fc5c90eb94e9d7b6c4cea84f140a12db04a43f9bd93064675"
TOL = 1e-6


def technical_parity(a, b, *, batch_a: int, batch_b: int) -> dict:
    """Compare only like-for-like numeric executions; reject confounded contexts."""
    a, b = np.asarray(a), np.asarray(b)
    if int(batch_a) != int(batch_b):
        raise ValueError(f"batch mismatch: {batch_a} != {batch_b}")
    if a.dtype != b.dtype:
        raise ValueError(f"dtype mismatch: {a.dtype} != {b.dtype}")
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} != {b.shape}")
    return {"batch": int(batch_a), "dtype": str(a.dtype), "max_abs": float(np.max(np.abs(a - b), initial=0))}


def gate(checks: dict) -> dict:
    rules = {
        "checkpoint_identity": bool(checks["checkpoint_identity"]),
        "head_h1": bool(checks["head_h1"]),
        "no_test": bool(checks["no_test"]),
        "causal_tail_invariant": bool(checks["causal_tail_invariant"]),
        "stream_reference_parity": float(checks["stream_reference_max_abs"]) <= TOL,
        "xy_only_mask": int(checks["xy_mask_violations"]) == 0,
        "real_faynt_output_parity": float(checks["faynt_output_max_abs"]) == 0.0,
    }
    failed = [name for name, passed in rules.items() if not passed]
    return {"status": "PASS" if not failed else "STOP", "rules": rules, "failed": failed}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--faynt", required=True, help="Faynt-10M-Arena directory; real CPU parity is mandatory")
    p.add_argument("--out", default=str(HERE / "w0_parity_result.json"))
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--threads", type=int, default=2)
    return p.parse_args()


def decode_h1(predictor, win, u, stage):
    import torch

    with torch.inference_mode():
        parts = predictor.model(win, u, stage, False)
        j = predictor.model.offsets.index(1)
        pj = [part[:, j] for part in parts]
        return predictor.model.heads.next_raw(win[:, -1], pj, u[:, 0, :, :14], predictor.vocab,
                                              predictor.model.dsd_h[j])


def faynt_pair(policy, game_a, game_b, seed: int):
    import torch
    from research.direct_present.diagnose import faynt_tensors

    state_a, state_b = faynt_tensors(policy, game_a), faynt_tensors(policy, game_b)
    cache_a = policy.init_cache(1, device="cpu")
    cache_b = policy.init_cache(1, device="cpu")
    gen_a = torch.Generator(device="cpu").manual_seed(seed)
    gen_b = torch.Generator(device="cpu").manual_seed(seed)
    reset = torch.tensor([True])
    with torch.inference_mode():
        a = policy.step(game_state_t=state_a, controller_t=state_a.p0.controller, cache=cache_a,
                        reset_mask=reset, temperature=1.0, generator=gen_a)
        b = policy.step(game_state_t=state_b, controller_t=state_b.p0.controller, cache=cache_b,
                        reset_mask=reset, temperature=1.0, generator=gen_b)
    pa = a.controller.as_packed_tensor().reshape(-1).float().cpu().numpy()
    pb = b.controller.as_packed_tensor().reshape(-1).float().cpu().numpy()
    return float(np.max(np.abs(pa - pb)))


def main():
    a = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(a.threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(a.threads))
    import torch
    import adapter_faynt as AF
    import data as DT
    import e1common as E

    torch.set_num_threads(a.threads)
    if torch.cuda.is_available():
        raise RuntimeError("offline parity requires CUDA_VISIBLE_DEVICES='' and CPU only")

    started = time.perf_counter()
    checkpoint, cache = Path(a.checkpoint), Path(a.cache)
    predictor = W.DirectH1Predictor(checkpoint, cache / "vocab.json", threads=a.threads)
    arrs, games = DT.load_cache(str(cache), splits=("val",), max_games={"val": 1},
                                context="research/yoshi_present W0 offline parity")
    if not games or any(g.get("split") != "val" for g in games):
        raise RuntimeError("parity input is not exclusively validation")
    block = DT.Block(arrs, games, device="cpu", keep_view=False)
    game = block.games[0]
    candidates = np.arange(predictor.hist - 1, game["n"] - 1, dtype=np.int64)
    n = min(a.samples, len(candidates))
    local_f = candidates[np.linspace(0, len(candidates) - 1, n, dtype=np.int64)]
    idx = torch.as_tensor(game["lstart"] + local_f)
    win = DT.gather(block.R, idx, -(predictor.hist - 1), 1)
    own_f1 = block.R[idx + 1, 0, E.CTRL0:E.CTRL0 + E.N_CTRL].numpy()
    opp_f = block.R[idx, 1, E.CTRL0:E.CTRL0 + E.N_CTRL].numpy()
    u_np = np.stack([W.causal_h1_controls(own_f1[k], opp_f[k], predictor.model.h_max) for k in range(n)])
    u = torch.from_numpy(u_np)
    stage = torch.full((n,), W.stage_index(game["stage"]), dtype=torch.long)
    reference = decode_h1(predictor, win, u, stage)

    # A causal GRU at offset one must be exactly insensitive to all later slots.
    rng = np.random.default_rng(20261124)
    changed = u.clone()
    changed[:, 1:] = torch.from_numpy(rng.normal(size=tuple(changed[:, 1:].shape)).astype(np.float32))
    changed_ref = decode_h1(predictor, win, changed, stage)
    tail_abs = float((reference - changed_ref).abs().max())

    stream_xy = []
    for k, f in enumerate(local_f):
        stream = int(k)
        predictor.reset(stream)
        for row in win[k].numpy():
            predictor.push(stream, row)
        stream_xy.append(predictor.predict(stream, own_f1[k], opp_f[k], game["stage"]))
    stream_xy = np.asarray(stream_xy, np.float32)
    ref_xy = reference[:, 1, :2].float().numpy()
    stream_abs = float(np.max(np.abs(stream_xy - ref_xy)))

    true_xy = block.R[idx + 1, 1, :2].numpy()
    persistence_xy = block.R[idx, 1, :2].numpy()
    rmse = lambda x: float(np.sqrt(np.mean((x - true_xy) ** 2)))

    from transformers import AutoModel
    policy = AutoModel.from_pretrained(a.faynt, trust_remote_code=True).eval().to("cpu")
    import slippi_ai.types as ST

    mask_violations = 0
    faynt_diffs = []
    for k, f in enumerate(local_f):
        base = AF.game_from_row(win[k, -1].numpy(), characters=(1, 1), stage_external=game["stage"],
                                frame_id=int(f), items=AF.EMPTY_ITEMS)
        ga = W.replace_rival_xy(base, float(ref_xy[k, 0]), float(ref_xy[k, 1]))
        gb = W.replace_rival_xy(base, float(stream_xy[k, 0]), float(stream_xy[k, 1]))
        changed_keys = {key for key, value in W.flatten(base).items() if value != W.flatten(ga)[key]}
        mask_violations += int(not changed_keys.issubset(set(W.POLICY_MASK)))
        faynt_diffs.append(faynt_pair(policy, AF.to_slippi(ga, ST), AF.to_slippi(gb, ST), 20261124 + k))

    checks = {
        "checkpoint_identity": predictor.checkpoint_sha256 == EXPECTED_CHECKPOINT_SHA256,
        "head_h1": 1 in predictor.model.offsets,
        "no_test": all(g["split"] == "val" for g in games),
        "causal_tail_invariant": tail_abs == 0.0,
        "causal_tail_max_abs": tail_abs,
        "stream_reference_max_abs": stream_abs,
        "xy_mask_violations": mask_violations,
        "faynt_output_max_abs": max(faynt_diffs, default=float("inf")),
    }
    result = {
        "schema": "yoshi_present_w0_parity.v1",
        "scope": "offline CPU, guarded validation only, no simulator/game, no independent test",
        "variant_locked_before_run": predictor.metadata(),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "torch": torch.__version__, "threads": a.threads,
                        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "torch_cuda_available": torch.cuda.is_available()},
        "data": {"split": "val", "games": len(games), "samples": n, "stage_external": game["stage"],
                 "contains_test": False},
        "checks": checks,
        "offline_xy": {"w0_rmse_coordinate": rmse(ref_xy),
                       "persistence_rmse_coordinate": rmse(persistence_xy),
                       "w0_minus_persistence_rmse": rmse(ref_xy) - rmse(persistence_xy)},
        "gate": gate(checks),
        "elapsed_seconds": time.perf_counter() - started,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["gate"]["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
