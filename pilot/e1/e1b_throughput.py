"""E1b: transiciones/s de política + dinámica juntas en GPU (imaginación fusionada).

Una transición = un frame de juego imaginado para N partidas en paralelo:
  π0 (arquitectura BC de E1) muestrea el mando de los DOS jugadores (dos pasadas: perspectiva de cada puerto, mismo
  π0 = ditto) -> W0-S-AR da x_{f+1} -> se desplaza la ventana de 16 frames. Todo en GPU, sin salir a la CPU.
Muestreo con Gumbel-max (capturable en CUDA graphs). Gatillos a 0 (π0 no los modela).

Protocolo del preregistro (puertas.E1b): CUDA graphs, sincronizado con torch.cuda.Event, batch ∈ {4.096; 16.384;
65.536} (el mayor que quepa), FP32 y BF16, 300 iteraciones de calentamiento, ≥ 5 repeticiones de ≥ 30 s, mediana.
Umbral: ≥ 63.370 transiciones/s (10 × 6.337 frames/s de la granja documentada; otra máquina: solo vale un cociente
grande). Pesos: los de los runs indicados (--bc-run, --w0s-run) o aleatorios (el coste no depende de los pesos).

Humo:   python -X utf8 pilot/e1/e1b_throughput.py --cache $E0_DATA/cache/e1_smoke --warmup 30 --reps 2 --seconds 3
E1b:    python -X utf8 pilot/e1/e1b_throughput.py --cache ... --bc-run RUN --w0s-run RUN   (valores del preregistro)
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import e1common as E  # noqa: E402
import data as DT  # noqa: E402
import models as MD  # noqa: E402

REF_FARM = 6337.0


def gumbel_argmax(logits):
    u = torch.rand_like(logits, dtype=torch.float32).clamp_(1e-6, 1 - 1e-6)
    return (logits.float() - torch.log(-torch.log(u))).argmax(-1)


def build(args, V, mu, sd, dsd):
    def enc():
        return MD.BlockEncoder(MD.Feat(V.n_act, V.a_lut.cpu(), mu, sd, emb=32), k=4, d=128, D=128, kind="prereg",
                               depth=2)
    pi = MD.BCModel(enc(), V.n_st, V.n_cs, hist=16, hid=256)
    w = MD.W0S(enc(), V.n_act, dsd, hist=16, hid=args.w0s_hid, n_bins=41)
    for m, run in ((pi, args.bc_run), (w, args.w0s_run)):
        if run:
            m.load_state_dict(torch.load(os.path.join(run, "ckpt.pt"), map_location="cpu", weights_only=False)["model"])
    pi.vocab = V
    return pi.cuda().eval(), w.cuda().eval()


class Sim:
    def __init__(self, pi, w, V, win, stage):
        self.pi, self.w, self.V = pi, w, V
        self.win, self.stage = win, stage
        self.N = len(win)
        self.st_xy = torch.stack(DT.Vocab.decode_cell(V.st_cells.clamp_min(0)), -1)    # [n_st, 2]
        self.cs_xy = torch.stack(DT.Vocab.decode_cell(V.cs_cells.clamp_min(0)), -1)

    @torch.no_grad()
    def step(self):
        win = self.win
        both = torch.cat([win, win.flip(-2)], 0)                       # perspectiva de cada puerto
        st2 = torch.cat([self.stage, self.stage], 0)
        bits, st, cs = self.pi(both, st2, False)
        b = (torch.rand_like(bits[:, 0], dtype=torch.float32) < torch.sigmoid(bits[:, 0].float())).float()
        sxy = self.st_xy[gumbel_argmax(st[:, 0])]
        cxy = self.cs_xy[gumbel_argmax(cs[:, 0])]
        u = torch.cat([b, sxy, cxy, torch.zeros_like(sxy)], -1)         # [2N, 14]
        u = torch.stack([u[:self.N], u[self.N:]], 1)                    # [N, 2, 14] (puerto 0, puerto 1)
        u_vis = torch.cat([u, torch.ones_like(u[..., :1])], -1)
        parts = self.w(win, u_vis, self.stage, False)
        new = self.w.heads.next_raw(win[:, -1], parts, u, self.V, self.w.dsd)
        self.win.copy_(torch.cat([win[:, 1:], new[:, None]], 1))


def measure(sim, args, use_graph, ac):
    step = sim.step
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), ac():
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(s)
    if use_graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), ac():
            step()
        run = g.replay
    else:
        def run():
            with ac():
                step()
    for _ in range(args.warmup):
        run()
    torch.cuda.synchronize()
    rates = []
    for _ in range(args.reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        n, t0 = 0, time.perf_counter()
        e0.record()
        while time.perf_counter() - t0 < args.seconds:
            for _ in range(args.chunk):
                run()
            n += args.chunk
            torch.cuda.synchronize()
        e1.record()
        torch.cuda.synchronize()
        rates.append(n * sim.N / (e0.elapsed_time(e1) / 1e3))
    return rates


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--bc-run", default=None)
    ap.add_argument("--w0s-run", default=None)
    ap.add_argument("--w0s-hid", type=int, default=512, help="512 ≈ W0-S de E1; súbelo para la dinámica de 5 M")
    ap.add_argument("--batches", default="4096,16384,65536")
    ap.add_argument("--precisions", default="fp32,bf16")
    ap.add_argument("--graphs", default="1,0")
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--attn", default="math")
    ap.add_argument("--vram-frac", type=float, default=0.85)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    # en Windows (WDDM), pasar de la VRAM no da OOM: se desborda a memoria compartida y todo se vuelve lentísimo.
    # Con una fracción fija, el asignador de torch lanza OOM y la configuración se marca como "no cabe".
    torch.cuda.set_per_process_memory_fraction(a.vram_frac)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from torch.nn.attention import SDPBackend, sdpa_kernel
    ctx = sdpa_kernel([dict(math=SDPBackend.MATH, flash=SDPBackend.FLASH_ATTENTION)[a.attn]])
    arrs, games = DT.load_cache(a.cache, context="e1b")
    voc = json.load(open(os.path.join(a.cache, "vocab.json"), encoding="utf-8"))
    tr = [g for g in games if g["split"] == "train"][:10]
    blk = DT.Block(arrs, tr, device="cuda")
    V = DT.Vocab(voc, device="cuda")
    R = blk.R
    mu, sd = R[..., :12].mean((0, 1)).cpu(), R[..., :12].std((0, 1)).clamp_min(1e-3).cpu()
    dsd = (R[1:, :, :12] - R[:-1, :, :12]).std((0, 1)).clamp_min(1e-3).cpu()
    pi, w = build(a, V, mu, sd, dsd)
    res = dict(n_params_policy=MD.n_params(pi), n_params_dynamics=MD.n_params(w), gpu=torch.cuda.get_device_name(0),
               torch=torch.__version__, attn=a.attn, tf32=False, protocol=dict(warmup=a.warmup, reps=a.reps,
                                                                             seconds=a.seconds),
               ref_farm_frames_per_s=REF_FARM, threshold=10 * REF_FARM, results=[])
    anc = blk.train_anchors(16, 1)
    rng = np.random.default_rng(0)
    with ctx:
        for prec in a.precisions.split(","):
            ac = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if prec == "bf16" else contextlib.nullcontext
            for B in map(int, a.batches.split(",")):
                for gflag in map(int, a.graphs.split(",")):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    idx = torch.as_tensor(rng.choice(anc, B), device="cuda")
                    win = DT.gather(R, idx, -15, 1).contiguous()
                    sim = Sim(pi, w, V, win, blk.stage[idx].contiguous())
                    r = dict(precision=prec, batch=B, cuda_graphs=bool(gflag))
                    try:
                        rates = measure(sim, a, bool(gflag), ac)
                        r.update(transitions_per_s_median=float(np.median(rates)), reps=rates,
                                 ratio_vs_farm=float(np.median(rates)) / REF_FARM,
                                 vram_peak_mb=torch.cuda.max_memory_allocated() / 2**20)
                    except torch.OutOfMemoryError as e:
                        r.update(error=f"OOM: {str(e)[:120]}")
                    except Exception as e:  # noqa: BLE001
                        r.update(error=f"{type(e).__name__}: {str(e)[:200]}")
                    print(json.dumps(r), flush=True)
                    res["results"].append(r)
                    del sim, win
    ok = [r for r in res["results"] if "transitions_per_s_median" in r]
    if ok:
        best = max(ok, key=lambda r: r["transitions_per_s_median"])
        res["best"] = best
        res["passes_threshold"] = best["transitions_per_s_median"] >= 10 * REF_FARM
    res["env"] = E.env_info(torch)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        E.dump_json(a.out, res)
    print(json.dumps({k: res[k] for k in ("n_params_policy", "n_params_dynamics")} | dict(best=res.get("best"))))


if __name__ == "__main__":
    main()
