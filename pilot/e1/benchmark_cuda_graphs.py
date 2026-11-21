"""Microbenchmark sintético FP32 de CUDA Graphs para el núcleo de un paso q de E1.

No carga caché, no entrena datos y no escribe checkpoints. Captura forward, loss, backward,
clip_grad_norm_ y AdamW. Selección/copia de lote, RNG del Stepper, OneCycleLR y validación quedan fuera.
"""
from __future__ import annotations

import argparse
import json
import time

import torch

import data as DT
import e1common as E
import models as MD
import train as TR


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--replays", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261121)
    return ap


def make_case(batch, seed):
    torch.manual_seed(seed)
    voc = {"actions": list(range(14, 55)), "sticks": [80 * 161 + 80], "csticks": [80 * 161 + 80]}
    V = DT.Vocab(voc, device="cuda")
    args = TR.parse_args(["--arm", "q", "--device", "cuda", "--precision", "fp32",
                          "--attn", "math", "--batch", str(batch)])
    z = torch.zeros(12)
    model = TR.build_model(args, V, z, torch.ones(12), torch.ones(12),
                           torch.ones(len(args.offsets), 12)).cuda().train()
    model.vocab = V
    rows = torch.zeros(batch, args.hist, 2, E.NC, device="cuda")
    rows[..., E.I_ACT] = 14
    rows[..., E.I_STK] = 4
    stage = torch.zeros(batch, dtype=torch.long, device="cuda")
    bits = torch.zeros(batch, 8, device="cuda")
    stick = torch.zeros(batch, dtype=torch.long, device="cuda")
    cstick = torch.zeros(batch, dtype=torch.long, device="cuda")
    return args, model, (rows, stage, bits, stick, cstick)


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, capturable=True)


def step(model, opt, static, clip=1.0):
    rows, stage, bits, stick, cstick = static
    opt.zero_grad(set_to_none=True)
    outs = model(rows, stage, False)
    loss = sum(MD.CtrlHeads.loss(outs, hi, bits, stick, cstick) for hi in range(len(model.horizons)))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip, foreach=True)
    opt.step()
    return loss


def warm(model, opt, static, n):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), TR.sdpa_ctx("math"):
        for _ in range(n):
            step(model, opt, static)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()


def elapsed_ms(fn, n):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = None
    for _ in range(n):
        out = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000 / n, out


def optimizer_max_abs(left_model, left_opt, right_model, right_opt):
    diffs = []
    for lp, rp in zip(left_model.parameters(), right_model.parameters()):
        for key in ("step", "exp_avg", "exp_avg_sq"):
            lv, rv = left_opt.state[lp][key], right_opt.state[rp][key]
            diffs.append(float((lv - rv).detach().abs().max()))
    return max(diffs, default=0.0)


def main(argv=None):
    process_t0 = time.perf_counter()
    a = parser().parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA no disponible")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    args, eager, static = make_case(a.batch, a.seed)
    _, graphed, graph_static = make_case(a.batch, a.seed)
    eager_opt, graph_opt = optimizer(eager), optimizer(graphed)
    warm(eager, eager_opt, static, a.warmup)
    warm(graphed, graph_opt, graph_static, a.warmup)

    result = dict(schema="E1-cuda-graphs-benchmark-v1", classification="benchmark_nonconfirmatory",
                  synthetic_only=True, trains_dataset=False, contains_test=False, arm="q", batch=a.batch,
                  precision="fp32", tf32=False, attention="math", warmup=a.warmup, replays=a.replays,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    try:
        graph = torch.cuda.CUDAGraph()
        before_capture = [p.detach().clone() for p in graphed.parameters()]
        with TR.sdpa_ctx("math"), torch.cuda.graph(graph):
            graph_loss = step(graphed, graph_opt, graph_static)
        torch.cuda.synchronize()
        capture_parameter_delta = max(float((a - b).detach().abs().max())
                                      for a, b in zip(before_capture, graphed.parameters()))

        # CUDA captura las operaciones pero no ejecuta el update: materializa exactamente un replay y alinea
        # eager con un único paso antes de comparar loss, optimizer y parámetros.
        graph.replay()
        torch.cuda.synchronize()
        replay_parameter_delta = max(float((a - b).detach().abs().max())
                                     for a, b in zip(before_capture, graphed.parameters()))
        with TR.sdpa_ctx("math"):
            eager_loss = step(eager, eager_opt, static)
        torch.cuda.synchronize()
        max_param_abs = max(float((x - y).detach().abs().max())
                            for x, y in zip(eager.parameters(), graphed.parameters()))
        optimizer_abs = optimizer_max_abs(eager, eager_opt, graphed, graph_opt)
        loss_abs = abs(float(eager_loss.detach()) - float(graph_loss.detach()))
        parity = loss_abs <= 1e-6 and max_param_abs <= 1e-6 and optimizer_abs <= 1e-6

        with TR.sdpa_ctx("math"):
            eager_ms, eager_last = elapsed_ms(lambda: step(eager, eager_opt, static), a.replays)
            graph_ms, _ = elapsed_ms(graph.replay, a.replays)
        final_param_abs = max(float((x - y).detach().abs().max())
                              for x, y in zip(eager.parameters(), graphed.parameters()))
        final_optimizer_abs = optimizer_max_abs(eager, eager_opt, graphed, graph_opt)
        final_loss_abs = abs(float(eager_last.detach()) - float(graph_loss.detach()))
        final_parity = final_loss_abs <= 1e-6 and final_param_abs <= 1e-6 and final_optimizer_abs <= 1e-6
        result.update(status="PASS" if parity and final_parity else "PARITY_FAIL", loss_abs_diff=loss_abs,
                      max_parameter_abs_diff=max_param_abs, max_optimizer_state_abs_diff=optimizer_abs,
                      parity_atol=1e-6,
                      capture_parameter_abs_delta=capture_parameter_delta,
                      first_replay_parameter_abs_delta=replay_parameter_delta,
                      final_loss_abs_diff=final_loss_abs, final_parameter_abs_diff=final_param_abs,
                      final_optimizer_state_abs_diff=final_optimizer_abs,
                      eager_step_ms=eager_ms, graph_replay_ms=graph_ms, speedup=eager_ms / graph_ms)
    except Exception as exc:  # informa la operación concreta sin ocultar que no hubo benchmark
        result.update(status="CAPTURE_UNSUPPORTED", exception_type=type(exc).__name__, exception=str(exc))

    result["captured"] = ["q forward", "controller loss", "backward", "clip_grad_norm foreach", "AdamW step"]
    result["outside_graph"] = [
        "Block gather and static-buffer copy",
        "Stepper perspective/regime RNG and rival-UNK RNG",
        "OneCycleLR host-side update",
        "validation, checkpointing and logging",
    ]
    result["arms_not_claimed"] = {
        "w0s_ar": "scheduled-sampling CUDA RNG uses an explicit Generator and changes with progress; it must be "
                  "registered/aligned before capture of the eight-step rollout",
        "w1l": "SIGReg allocates random projection A with torch.randn every step; RNG replay parity and allocation "
               "must be validated before capturing the full objective",
    }
    result["process_wall_seconds"] = time.perf_counter() - process_t0
    result["billable_cost_usd"] = 0.0
    result["cost_basis"] = "GPU local; no instancia RunPod iniciada"
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
