"""Bloques q_route para el evaluador focal: q-act, q-seq y directo + K cadenas."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as Fn

import data as DT
import e1common as E
import evaluate as EV
import focal_metrics as FM


def _np(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().cpu().numpy() if x.is_floating_point() else x.detach().cpu().numpy()


def _finish(cols: dict) -> dict:
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in cols.items()}


def _chunks(f: np.ndarray, batch: int):
    for c0 in range(0, len(f), batch):
        yield f[c0:c0 + batch]


def _regime(params: dict) -> str:
    r = params.get("regime", "I_full")
    if r not in ("I_full", "I_human"):
        raise ValueError(f"régimen desconocido: {r}")
    return r


def _action(cols, p: torch.Tensor, y: torch.Tensor):
    pred = p.argmax(-1)
    cols["conf"].append(_np(p.max(-1).values).astype(np.float64))
    cols["pred"].append(_np(pred).astype(np.int32))
    cols["true"].append(_np(y).astype(np.int32))
    cols["correct"].append(_np(pred == y).astype(np.uint8))
    cols["eligible"].append(np.ones(len(y), np.uint8))  # OTHER forma parte del espacio de clases
    cols["nll"].append(_np(Fn.nll_loss(p.clamp_min(1e-12).log(), y, reduction="none")).astype(np.float32))


@FM.register("q_act_rc", version="1", roles=("model",), reducers=("rc", "action"),
             lookahead=lambda p: max(p.get("horizons", (7, 13, 19))))
@torch.no_grad()
def q_act_rc(ctx: FM.UnitContext) -> dict:
    """q-act por (ancla, puerto rival, h), incluida la clase OTHER."""
    q, f, regime = ctx.models["model"], ctx.f, _regime(ctx.params)
    hs = [int(h) for h in ctx.params.get("horizons", (7, 13, 19))]
    if any(h not in q.act_h for h in hs):
        raise ValueError(f"q-act no contiene todos los horizontes pedidos: {hs} vs {q.act_h}")
    cols = defaultdict(list)
    for port in (0, 1):
        for fb in _chunks(f, ctx.batch):
            sp = torch.full((len(fb),), 1 - port, dtype=torch.long)
            win = DT.persp(ctx.rows(fb, -(q.hist - 1), 1), sp).to(ctx.device)
            stage = ctx.stage(fb).to(ctx.device)
            _, _, route = q._route_inputs(win, stage, regime)
            for h in hs:
                p = Fn.softmax(route["act"][:, q.act_h.index(h)].float(), -1)
                y = DT.q_act_target(DT.persp(ctx.row(fb, h), sp).to(ctx.device), ctx.V, 1)
                _action(cols, p, y)
                cols["f"].append(fb.astype(np.int64))
                cols["port"].append(np.full(len(fb), port, np.int8))
                cols["h"].append(np.full(len(fb), h, np.int16))
                cols["event"].append(ctx.event(fb, port, h).astype(np.uint8))
    return _finish(cols)


@FM.register("q_seq_chain", version="1", roles=("model",), reducers=("q_chain",),
             lookahead=lambda p: max(p.get("horizons", (7, 13, 19))))
@torch.no_grad()
def q_seq_chain(ctx: FM.UnitContext) -> dict:
    """NLL acumulada y media por paso de la cadena real bajo q-seq."""
    q, f, regime = ctx.models["model"], ctx.f, _regime(ctx.params)
    hs = sorted({int(h) for h in ctx.params.get("horizons", (7, 13, 19))})
    L = max(hs)
    if q.seq_h < L:
        raise ValueError(f"q-seq llega a {q.seq_h}, se pidió {L}")
    cols = defaultdict(list)
    for port in (0, 1):
        for fb in _chunks(f, ctx.batch):
            sp = torch.full((len(fb),), 1 - port, dtype=torch.long)
            rows = DT.persp(ctx.rows(fb, -(q.hist - 1), L + 1), sp).to(ctx.device)
            win = rows[:, :q.hist]
            u = rows[:, q.hist:q.hist + L, 1, E.CTRL0:E.CTRL0 + E.N_CTRL]
            step = q.chain_logprob(win, ctx.stage(fb).to(ctx.device), regime, u)
            for h in hs:
                z = step[:, :h]
                cols["f"].append(fb.astype(np.int64))
                cols["port"].append(np.full(len(fb), port, np.int8))
                cols["h"].append(np.full(len(fb), h, np.int16))
                cols["chain_nll"].append(_np(z.sum(1)).astype(np.float32))
                cols["chain_step_nll"].append(_np(z.mean(1)).astype(np.float32))
    return _finish(cols)


@FM.register("direct_qseqK", version="1", roles=("model", "q"), reducers=("rc", "action"),
             lookahead=lambda p: max(p.get("horizons", (7, 13, 19))))
@torch.no_grad()
def direct_qseqK(ctx: FM.UnitContext) -> dict:
    """Acción futura del rival del predictor directo, marginalizada sobre K cadenas coherentes de q-seq."""
    model, q, f = ctx.models["model"], ctx.models["q"], ctx.f
    regime = _regime(ctx.params)
    hs = [int(h) for h in ctx.params.get("horizons", (7, 13, 19)) if int(h) in model.offsets]
    if not hs:
        raise ValueError("ningún horizonte pedido está entre los offsets del predictor directo")
    K = int(ctx.params.get("K", 8))
    if K < 1:
        raise ValueError("K debe ser positivo")
    L = max(hs)
    if q.seq_h < L:
        raise ValueError(f"q-seq llega a {q.seq_h}, el directo pide {L}")
    cols = defaultdict(list)
    for port in (0, 1):
        persp = 1 - port
        for fb in _chunks(f, ctx.batch):
            sp = torch.full((len(fb),), persp, dtype=torch.long)
            win = DT.persp(ctx.rows(fb, -(model.hist - 1), 1), sp).to(ctx.device)
            stage = ctx.stage(fb).to(ctx.device)
            future = DT.persp(ctx.rows(fb, 1, L + 1), sp)[..., E.CTRL0:E.CTRL0 + E.N_CTRL].to(ctx.device)
            oracle = torch.cat([future, torch.ones_like(future[..., :1])], -1)
            chain = q.sample_chains(win, stage, regime, L - 1, K, ctx.gen("qseq", port))
            u = EV.direct_u_seq_with_rival(oracle, chain, K)
            if model.h_max > L:
                u = torch.cat([u, torch.zeros(len(u), model.h_max - L, 2, u.shape[-1], device=u.device)], 1)
            parts = model(DT.apply_regime(win, regime).repeat_interleave(K, 0), u,
                          stage.repeat_interleave(K, 0), regime == "I_human")
            for h in hs:
                logits = parts[0][:, model.offsets.index(h)]
                mix = EV.mix_action_probs(logits, K)[:, 1]  # rival en la perspectiva
                y = DT.q_act_target(DT.persp(ctx.row(fb, h), sp).to(ctx.device), ctx.V, 1)
                _action(cols, mix, y)
                cols["f"].append(fb.astype(np.int64))
                cols["port"].append(np.full(len(fb), port, np.int8))
                cols["h"].append(np.full(len(fb), h, np.int16))
                cols["event"].append(ctx.event(fb, port, h).astype(np.uint8))
    return _finish(cols)


@FM.register_reducer("q_chain")
def reduce_q_chain(rows: dict, params: dict) -> list:
    out = []
    for (gi, h), g in FM._groups(rows, ("gi", "h")):
        out.append(FM.mean_record("chain_nll", h, "all", gi, g["chain_nll"]))
        out.append(FM.mean_record("chain_step_nll", h, "all", gi, g["chain_step_nll"]))
    return out
