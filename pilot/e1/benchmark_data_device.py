"""Benchmark sintético no confirmatorio de residencia CPU/CUDA; no entrena ni abre cache/test."""
from __future__ import annotations

import json
import time

import numpy as np
import torch

import data as DT
import e1common as E
import models as MD
import train as TR


def synthetic_block(device, n=8192):
    rng = np.random.default_rng(20261121)
    arrs = {k: np.zeros((n, 2), dtype=np.dtype(DT.C.DTYPES[k])) for k in DT.C.ALL_FIELDS}
    for key in ("pos_x", "pos_y", "vel_air_x_self", "vel_y_self", "vel_x_attack", "vel_y_attack",
                "vel_ground_x_self", "percent", "shield"):
        arrs[key][:] = rng.normal(size=(n, 2)).astype(arrs[key].dtype)
    arrs["action"][:] = rng.integers(14, 40, size=(n, 2), dtype=arrs["action"].dtype)
    arrs["stocks"][:] = 4
    arrs["projectiles"] = np.zeros((n, E.ITEM_SLOTS, E.ITEM_DIM), np.float32)
    game = dict(sha1="c" * 40, split="train", stage=2, start=0, n=n)
    return DT.Block(arrs, [game], device=device)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA no disponible")
    torch.manual_seed(20261121)
    cpu, gpu = synthetic_block("cpu"), synthetic_block("cuda")
    offsets = [1, 4, 8]
    s_cpu = TR.stats(cpu, offsets, seed=7, n=4096)
    s_gpu = TR.stats(gpu, offsets, seed=7, n=4096)
    stats_equal = all(torch.equal(a, b) for a, b in zip(s_cpu, s_gpu))

    idx_np = cpu.train_anchors(16, 9)[:1024]
    idx_cpu = torch.as_tensor(idx_np)
    idx_gpu = idx_cpu.cuda()
    rows_cpu = DT.gather(cpu.R, idx_cpu, -15, 9).cuda()
    rows_gpu = DT.gather(gpu.R, idx_gpu, -15, 9)
    rows_equal = torch.equal(rows_cpu, rows_gpu)

    args = TR.parse_args(["--arm", "w0s", "--device", "cuda", "--seed", "11"])
    step_cpu, step_gpu = TR.Stepper(args, None, cpu, None), TR.Stepper(args, None, gpu, None)
    batch_cpu = step_cpu.batch(idx_np)
    batch_gpu = step_gpu.batch(idx_np)
    sampled_batch_equal = all(torch.equal(left.cpu(), right.cpu())
                              for left, right in zip(batch_cpu, batch_gpu))

    # Misma inicialización y mismas entradas: predicciones bit a bit idénticas.
    voc = {"actions": list(range(14, 41)), "sticks": [80 * 161 + 80], "csticks": [80 * 161 + 80]}
    V = DT.Vocab(voc, device="cuda")
    feat = MD.Feat(V.n_act, V.a_lut.cpu(), s_cpu[0], s_cpu[1], emb=8)
    model = MD.Prereg16Encoder(feat, d=32, D=16, depth=1, proj_hidden=32).cuda().eval()
    stage = torch.zeros(len(idx_np), dtype=torch.long, device="cuda")
    with torch.no_grad():
        pred_cpu = model(MD.to_blocks(rows_cpu[:, :16], 4), stage)[1]
        pred_gpu = model(MD.to_blocks(rows_gpu[:, :16], 4), stage)[1]
    predictions_equal = torch.equal(pred_cpu, pred_gpu)

    def timed(block, idx, reps=30):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            out = DT.gather(block.R, idx, -15, 9).to("cuda", non_blocking=True)
        _ = out.sum()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps

    cpu_s = timed(cpu, idx_cpu)
    gpu_s = timed(gpu, idx_gpu)
    result = dict(schema="E1-data-device-benchmark-v1", classification="benchmark_nonconfirmatory",
                  synthetic_only=True, trains_model=False, contains_test=False, seed=20261121,
                  gpu=torch.cuda.get_device_name(), batch=1024, window_frames=24,
                  stats_bitwise_equal=stats_equal, gathered_rows_bitwise_equal=rows_equal,
                  sampled_batch_bitwise_equal=sampled_batch_equal,
                  predictions_bitwise_equal=predictions_equal, cpu_resident_gather_h2d_ms=cpu_s * 1000,
                  cuda_resident_gather_ms=gpu_s * 1000, speedup=cpu_s / gpu_s)
    print(json.dumps(result, indent=2))
    if not (stats_equal and rows_equal and sampled_batch_equal and predictions_equal):
        raise SystemExit("falló paridad")


if __name__ == "__main__":
    main()
