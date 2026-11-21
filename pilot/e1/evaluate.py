"""Evaluación de E1 con las MISMAS métricas, anclas y subconjuntos que E0 (metrics.Acc, common.event_masks,
floors.PER_GAME_*), para poder comparar contra los suelos de `floors_e1.py`.

Variantes de mandos futuros para la dinámica (W0-S, directo, W1-L):
- oracle_u          mandos reales de ambos (ORACLE: cota, nunca rival justo de los suelos);
- persist_u         u_{f+k} = u_f para ambos (misma información que los suelos);
- shuffled_u        secuencia real de otra ancla del lote (control de acciones barajadas);
- unk_opp           propios reales (cola comprometida), rival UNK (O1, solo diagnóstico; requiere riv_unk_p > 0);
- present_persist   propios reales, rival persistente;
- present_q         propios reales, rival muestreado de q en bucle cerrado sobre el estado imaginado, K hipótesis
                    (solo W0-S; métricas = esperanza sobre las K hipótesis; la acción además como mezcla `_mix`).
Las variantes asimétricas (unk_opp, present_*) se evalúan desde las dos perspectivas y se registran por separado el
estado propio (`_self`) y el del rival (`_opp`). Las simétricas registran los dos puertos, como E0.
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

import e1common as E  # noqa: E402
import data as DT  # noqa: E402
import models as MD  # noqa: E402

import common as C  # noqa: E402
import floors as FL  # noqa: E402
import metrics as M  # noqa: E402

import predictability as PRD  # noqa: E402  (pilot/e0/predictability.py: table_fit, COMMIT, MIN_N)

SYM_VARIANTS = ("oracle_u", "persist_u", "shuffled_u")


def mech_context(act, af, air, hitlag, hitstun):
    """Contexto mecánico de predictability.py: (acción, bin de action_frame, airborne, hitlag>0, hitstun>0)."""
    act = np.asarray(act).astype(np.int64)
    return (((act * C.AF_BINS + C.af_bin(af)) * 2 + np.asarray(air).astype(np.int64)) * 4
            + (np.asarray(hitlag) > 0) * 2 + (np.asarray(hitstun) > 0))


class CommitTable:
    """Frames 'comprometidos' a horizonte h (misma definición que E0c, pilot/e0/predictability.py): en TRAIN,
    P(acción mayoritaria en f+h | contexto en f) >= COMMIT (0,95) con n >= MIN_N (20). El resto son 'de decisión'.
    Solo añade subconjuntos (committed, decision, event_committed, event_decision); no cambia ninguna métrica."""

    def __init__(self, games_views, hs, commit=PRD.COMMIT, min_n=PRD.MIN_N, chunk_pairs=1 << 20):
        self.commit, self.min_n, self.keys = commit, min_n, {}
        for h in hs:
            self.keys[h] = self._fit_h(games_views, h, commit, min_n, chunk_pairs)

    @classmethod
    def _fit_h(cls, games_views, h, commit, min_n, chunk_pairs):
        """Histogramas dispersos por bloques; equivale a ``table_fit(concat(keys), concat(y))``.

        El par (contexto, acción) se empaqueta en uint64. Cada bloque se reduce antes de conservarlo y la
        segunda reducción combina solo histogramas parciales. Así el buffer crudo queda acotado aunque train
        contenga decenas de millones de frames.
        """
        if chunk_pairs <= 0:
            raise ValueError("chunk_pairs debe ser positivo")
        pending, pending_n = [], 0
        hist_codes, hist_counts = [], []

        def flush():
            nonlocal pending, pending_n
            if not pending:
                return
            codes, counts = np.unique(np.concatenate(pending), return_counts=True)
            hist_codes.append(codes)
            hist_counts.append(counts.astype(np.int64, copy=False))
            pending, pending_n = [], 0

        for view in games_views:
            n = len(view["action"])
            if n <= h:
                continue
            for port in (0, 1):
                context = cls.ctx(view, port)[:n - h]
                target = np.asarray(view["action"][h:, port]).astype(np.int64, copy=False)
                if len(target) and (target.min() < 0 or target.max() > np.iinfo(np.uint16).max):
                    raise ValueError("action fuera del rango uint16")
                codes = (context.astype(np.uint64, copy=False) << np.uint64(16)) | target.astype(np.uint64)
                offset = 0
                while offset < len(codes):
                    take = min(chunk_pairs - pending_n, len(codes) - offset)
                    pending.append(codes[offset:offset + take])
                    pending_n += take
                    offset += take
                    if pending_n == chunk_pairs:
                        flush()
        flush()
        if not hist_codes:
            return np.empty(0, np.int64)

        codes = np.concatenate(hist_codes)
        weights = np.concatenate(hist_counts)
        order = np.argsort(codes, kind="stable")
        codes, weights = codes[order], weights[order]
        pair_start = np.r_[True, codes[1:] != codes[:-1]]
        starts = np.flatnonzero(pair_start)
        pair_codes = codes[starts]
        pair_counts = np.add.reduceat(weights, starts)

        keys = (pair_codes >> np.uint64(16)).astype(np.int64)
        key_start = np.r_[True, keys[1:] != keys[:-1]]
        starts = np.flatnonzero(key_start)
        unique_keys = keys[starts]
        totals = np.add.reduceat(pair_counts, starts)
        best_counts = np.maximum.reduceat(pair_counts, starts)
        return unique_keys[(best_counts / totals >= commit) & (totals >= min_n)]

    @staticmethod
    def ctx(v, p):
        return mech_context(v["action"][:, p], v["action_frame"][:, p], v["airborne"][:, p], v["hitlag_left"][:, p],
                            v["hitstun_left"][:, p])

    def masks(self, v, p, f, h, ev):
        if h not in self.keys:
            return {}
        c = np.isin(self.ctx(v, p)[f], self.keys[h])
        return {"committed": c, "decision": ~c, "event_committed": ev & c, "event_decision": ev & ~c}
ASYM_VARIANTS = ("unk_opp", "present_persist", "present_q")
PG_FIELDS = set(FL.PER_GAME_FIELDS) | {"return"}
PG_SUBSETS = set(FL.PER_GAME_SUBSETS) | {"committed", "decision", "event_committed", "event_decision"}


class Recorder:
    """Acumula filas con el formato de E0. `np_vocab` es floors.Vocab (numpy), idéntico a E0."""

    def __init__(self, np_vocab, seed, commit: CommitTable | None = None):
        self.acc, self.pg = M.Acc(), M.Acc()
        self.V, self.seed, self.commit = np_vocab, seed, commit

    def put(self, model, family, field, h, masks, pred, true, gid, nll=None, kind="disc"):
        for sname, m in masks.items():
            key = (model, family, field, h, sname, self.seed)
            if kind == "cont":
                self.acc.cont(key, pred, true, m)
                if field in PG_FIELDS and sname in PG_SUBSETS:
                    self.pg.cont(key + (gid,), pred, true, m)
            else:
                self.acc.disc(key, pred, true, m, nll)
                if field in PG_FIELDS and sname in PG_SUBSETS:
                    self.pg.disc(key + (gid,), pred, true, m, nll)

    def dyn(self, model, g, f, h, P, Tt, ports=(0, 1), K=1, nll_action=None, tag_ports=None,
            action_pred_classes=None):
        """P, Tt [n·K, 2, NC] numpy (Tt verdad en f+h). Registra campos de E0 por puerto (masks de E0)."""
        v = g["view"]
        gid = g["sha1"][:10]
        for p in ports:
            masks = C.event_masks(v, p, f, h)
            if self.commit is not None:
                masks.update(self.commit.masks(v, p, f, h, masks["event"]))
            if K > 1:
                masks = {k: np.repeat(m, K) for k, m in masks.items()}
            name = model if tag_ports is None else f"{model}_{tag_ports[p]}"
            for i, c in enumerate(C.CONT):
                self.put(name, "dyn", c, h, masks, P[:, p, i], Tt[:, p, i], gid, kind="cont")
            pred_action = (self.V.act(P[:, p, E.I_ACT].astype(np.int64)) if action_pred_classes is None
                           else np.asarray(action_pred_classes)[:, p])
            self.put(name, "dyn", "action", h, masks, pred_action,
                     self.V.act(Tt[:, p, E.I_ACT].astype(np.int64)), gid,
                     None if nll_action is None else nll_action[:, p])
            for name_f, col, k, off in E.DISC_HEADS:
                self.put(name, "dyn", name_f, h, masks, P[:, p, col].astype(np.int64) + off,
                         Tt[:, p, col].astype(np.int64) + off, gid)

    def write(self, run_dir, prefix="metrics"):
        E.write_metric_rows(run_dir, self.acc, self.pg, FL.kind_of, prefix)


def _np(x):
    return x.detach().float().cpu().numpy()


def eval_games(blk):
    for g in blk.games:
        f = C.anchors(g["n"])
        if len(f):
            yield g, f


def _true_rows(blk, g, f, h):
    return _np(blk.R[torch.as_tensor(g["lstart"] + f + h, device=blk.R.device)])


def _future_ctrl(blk, idx, hmax):
    """Mandos reales u_{f+1..f+hmax} [B, hmax, 2, 14] (en orden de puertos original)."""
    return DT.gather(blk.R, idx, 1, hmax + 1)[..., E.CTRL0:E.CTRL0 + E.N_CTRL]


def _variant_ctrl(var, fut, win0, perm):
    """Secuencia de mandos futuros (crudos + vis) [B, hmax, 2, 15] para una variante (ranura 0 = yo)."""
    vis = torch.ones_like(fut[..., :1])
    last = win0[:, -1:, :, E.CTRL0:E.CTRL0 + E.N_CTRL].expand_as(fut)
    if var == "oracle_u":
        u = fut.clone()
    elif var == "persist_u":
        u = last.clone()
    elif var == "shuffled_u":
        u = fut[perm].clone()
    elif var == "unk_opp":
        u = fut.clone()
        u[..., 1, :] = 0
        vis = vis.clone()
        vis[..., 1, :] = 0
    elif var == "present_persist":
        u = fut.clone()
        u[..., 1, :] = last[..., 1, :]
    else:
        raise ValueError(var)
    return torch.cat([u, vis], -1)


# ---------------------------------------------------------------- W0-S (rollout AR de 1 frame)
@torch.no_grad()
def eval_w0s(model, blk, V, rec, args, name="w0s", q_model=None, q_hide=False):
    model.eval()
    hist = model.hist
    hide = args.regime == "I_human"
    hs_sym = [h for h in E.H_DYN]
    hs_asym = [h for h in E.H_DYN if h <= max(E.D_PRESENT)]
    variants = [v for v in args.eval_variants if v in SYM_VARIANTS + ASYM_VARIANTS]
    if q_model is None:
        variants = [v for v in variants if v != "present_q"]
    gshuf = np.random.default_rng(1000 + args.seed)
    t0, n_fwd = time.time(), 0
    for gi, (g, f) in enumerate(eval_games(blk)):
        idx_all = torch.as_tensor(g["lstart"] + f, device=blk.R.device)
        for var in variants:
            asym = var in ASYM_VARIANTS
            hs = hs_asym if asym else hs_sym
            hmax = max(hs)
            persps = (0, 1) if asym else (0,)
            K = args.K if var == "present_q" else 1
            for p in persps:
                preds = {h: [] for h in hs}
                nlls = {h: [] for h in hs}
                action_classes = {h: [] for h in hs}
                mix = {h: [] for h in hs} if K > 1 else None
                # sample_q consume tensores del modelo; el generador debe vivir en ese mismo dispositivo,
                # aunque Block/idx permanezcan en CPU para ahorrar VRAM.
                gen = model_generator(q_model if q_model is not None else model,
                                      hash((args.seed, gi, p)) % (2**31))
                for c0 in range(0, len(f), args.eval_batch):
                    idx = idx_all[c0:c0 + args.eval_batch]
                    B = len(idx)
                    sp = torch.full((B,), p, device=idx.device, dtype=torch.long)
                    win0 = DT.persp(DT.gather(blk.R, idx, -(hist - 1), 1), sp).to(args.device)
                    fut = DT.persp(_future_ctrl(blk, idx, hmax), sp).to(args.device)
                    stage = blk.stage[idx].to(args.device)
                    perm = torch.from_numpy(gshuf.permutation(B)).to(args.device)
                    if var == "present_q":
                        u_seq = _variant_ctrl("oracle_u", fut, win0, perm)        # propios reales; rival se muestrea
                        win = win0.repeat_interleave(K, 0)
                        u_seq = u_seq.repeat_interleave(K, 0)
                        stage_k = stage.repeat_interleave(K, 0)
                    else:
                        u_seq = _variant_ctrl(var, fut, win0, perm)
                        win, stage_k = win0.clone(), stage
                    for k in range(1, hmax + 1):
                        u = u_seq[:, k - 1].clone()
                        if var == "present_q":
                            u[:, 1, :14] = sample_q(q_model, DT.apply_regime(win, "I_human" if q_hide else "I_full"),
                                                    stage_k, V, win[:, -1, 1, E.CTRL0:E.CTRL0 + E.N_CTRL], gen,
                                                    q_hide)
                            u[:, 1, 14] = 1
                        with _ac(args):
                            parts = model(DT.apply_regime(win, args.regime), u, stage_k, hide)
                        n_fwd += len(win)
                        if k in preds:
                            sp_k = sp.repeat_interleave(K, 0) if K > 1 else sp
                            ya = V.act(DT.persp(blk.R[idx + k], sp)[..., E.I_ACT].to(args.device))
                            ya = ya.clamp(max=model.heads.n_act - 1)
                            if K > 1:
                                ya = ya.repeat_interleave(K, 0)
                            nlls[k].append(DT.persp(Fn.cross_entropy(
                                parts[0].float().permute(0, 2, 1), ya, reduction="none")[..., None], sp_k)[..., 0])
                            ai = parts[0].argmax(-1)
                            action_classes[k].append(DT.persp(ai[..., None], sp_k)[..., 0])
                        new = model.heads.next_raw(win[:, -1], parts, u[..., :14], V, model.dsd)
                        if k in preds:
                            preds[k].append(DT.persp(new, sp.repeat_interleave(K, 0) if K > 1 else sp))
                            if mix is not None:
                                pa = Fn.softmax(parts[0].float(), -1).reshape(B, K, 2, -1).mean(1)
                                mix[k].append(DT.persp(pa, sp))
                        win = torch.cat([win[:, 1:], new[:, None]], 1)
                for h in hs:
                    P = _np(torch.cat(preds[h]))
                    Tt = np.repeat(_true_rows(blk, g, f, h), K, 0)
                    nl = _np(torch.cat(nlls[h]))
                    ac = _np(torch.cat(action_classes[h])).astype(np.int64, copy=False)
                    if asym:
                        tags = {p: "self", 1 - p: "opp"}
                        rec.dyn(f"{name}_{var}", g, f, h, P, Tt, ports=(0, 1), K=K,
                                nll_action=nl, tag_ports=tags, action_pred_classes=ac)
                    else:
                        rec.dyn(f"{name}_{var}", g, f, h, P, Tt, K=K, nll_action=nl,
                                action_pred_classes=ac)
                    if mix is not None:
                        pm = _np(torch.cat(mix[h]))                      # [n, 2, n_act]
                        Tt1 = _true_rows(blk, g, f, h)
                        ya = rec.V.act(Tt1[:, :, E.I_ACT].astype(np.int64))
                        ya = np.minimum(ya, pm.shape[-1] - 1)
                        for q_port, tag in ((p, "self"), (1 - p, "opp")):
                            masks = C.event_masks(g["view"], q_port, f, h)
                            pr = pm[:, q_port]
                            nll = -np.log(np.clip(pr[np.arange(len(f)), ya[:, q_port]], 1e-12, 1))
                            if rec.commit is not None:
                                masks.update(rec.commit.masks(g["view"], q_port, f, h, masks["event"]))
                            for nm_ in (f"{name}_{var}_mix_{tag}", f"{name}_{var}_mix"):   # _mix: ambos puertos
                                rec.put(nm_, "dyn", "action", h, masks, pr.argmax(-1), ya[:, q_port],
                                        g["sha1"][:10], nll)
    model.train()
    return dict(eval_seconds=time.time() - t0, eval_forward_samples=n_fwd)


def model_generator(model, seed):
    """Generador en el dispositivo real del modelo, independiente de dónde resida Block."""
    return torch.Generator(device=next(model.parameters()).device).manual_seed(seed)


def sample_q(q_model, win, stage, V, prev_u, gen, hide):
    """Muestra el mando del rival (ranura 1) en el frame siguiente con la cabeza h=1 de q -> [B, 14] crudo."""
    with torch.autocast(device_type=win.device.type, enabled=False):
        outs = q_model(win, stage, hide)
    hi = q_model.horizons.index(1)
    pb = torch.sigmoid(outs[0][:, hi].float())
    bits = (torch.rand(pb.shape, generator=gen, device=pb.device) < pb).float()
    st = torch.multinomial(Fn.softmax(outs[1][:, hi].float(), -1), 1, generator=gen)[:, 0]
    cs = torch.multinomial(Fn.softmax(outs[2][:, hi].float(), -1), 1, generator=gen)[:, 0]
    u = prev_u.clone()
    u[:, :8] = bits
    for cls, cells, col in ((st, V.st_cells, 8), (cs, V.cs_cells, 10)):
        cell = cells[cls]
        x, y = DT.Vocab.decode_cell(cell.clamp_min(0))
        other = cell < 0                                     # OTHER: se mantiene la celda previa
        u[:, col] = torch.where(other, prev_u[:, col], x)
        u[:, col + 1] = torch.where(other, prev_u[:, col + 1], y)
    return u


# ---------------------------------------------------------------- directo (P2)
@torch.no_grad()
def eval_direct(model, blk, V, rec, args, name="w0s_direct"):
    model.eval()
    hist, hmax = model.hist, model.h_max
    hide = args.regime == "I_human"
    hs = [h for h in E.H_DYN if h in model.offsets]
    variants = [v for v in args.eval_variants if v in SYM_VARIANTS + ("unk_opp", "present_persist")]
    gshuf = np.random.default_rng(1000 + args.seed)
    t0, n_fwd = time.time(), 0
    for g, f in eval_games(blk):
        idx_all = torch.as_tensor(g["lstart"] + f, device=blk.R.device)
        for var in variants:
            asym = var in ASYM_VARIANTS
            for p in ((0, 1) if asym else (0,)):
                preds = {h: [] for h in hs}
                nlls = {h: [] for h in hs}
                action_classes = {h: [] for h in hs}
                for c0 in range(0, len(f), args.eval_batch):
                    idx = idx_all[c0:c0 + args.eval_batch]
                    B = len(idx)
                    sp = torch.full((B,), p, device=idx.device, dtype=torch.long)
                    win0 = DT.persp(DT.gather(blk.R, idx, -(hist - 1), 1), sp).to(args.device)
                    fut = DT.persp(_future_ctrl(blk, idx, hmax), sp).to(args.device)
                    perm = torch.from_numpy(gshuf.permutation(B)).to(args.device)
                    u_seq = _variant_ctrl(var, fut, win0, perm)
                    with _ac(args):
                        parts = model(DT.apply_regime(win0, args.regime), u_seq, blk.stage[idx].to(args.device), hide)
                    n_fwd += B
                    last = win0[:, -1]
                    for h in hs:
                        j = model.offsets.index(h)
                        pj = [x[:, j] for x in parts]
                        new = model.heads.next_raw(last, pj, u_seq[:, h - 1, :, :14], V, model.dsd_h[j])
                        preds[h].append(DT.persp(new, sp))
                        # La clase OTHER/UNK se conserva como predicción categórica. ``next_raw`` sustituye
                        # OTHER por la acción anterior para reconstruir una fila, lo que no debe inflar accuracy.
                        ai = pj[0].argmax(-1)
                        action_classes[h].append(DT.persp(ai[..., None], sp)[..., 0])
                        ya = V.act(DT.persp(blk.R[idx + h], sp)[..., E.I_ACT].to(args.device))
                        ya = ya.clamp(max=model.heads.n_act - 1)
                        nl = Fn.cross_entropy(pj[0].float().permute(0, 2, 1), ya, reduction="none")
                        nlls[h].append(DT.persp(nl[..., None], sp)[..., 0])
                for h in hs:
                    P = _np(torch.cat(preds[h]))
                    Tt = _true_rows(blk, g, f, h)
                    nl = _np(torch.cat(nlls[h]))
                    tags = {p: "self", 1 - p: "opp"} if asym else None
                    ac = _np(torch.cat(action_classes[h])).astype(np.int64, copy=False)
                    rec.dyn(f"{name}_{var}", g, f, h, P, Tt, nll_action=nl, tag_ports=tags,
                            action_pred_classes=ac)
    model.train()
    return dict(eval_seconds=time.time() - t0, eval_forward_samples=n_fwd)


# ---------------------------------------------------------------- q y BC (mismo códec y métricas que E0)
@torch.no_grad()
def eval_ctrl(model, blk, V, rec, args, name):
    """q: rival = ranura 1 (puerto p del rival -> yo = 1-p). BC: yo = ranura 0 (puerto p)."""
    model.eval()
    hist = model.hist
    hide = args.regime == "I_human"
    t0, n_fwd = time.time(), 0
    for g, f in eval_games(blk):
        gid = g["sha1"][:10]
        idx_all = torch.as_tensor(g["lstart"] + f, device=blk.R.device)
        for p in range(2):                        # p = puerto cuyo mando se predice
            self_port = (1 - p) if model.slot == 1 else p
            res = {h: dict(bits=[], st=[], cs=[]) for h in model.horizons}
            for c0 in range(0, len(f), args.eval_batch):
                idx = idx_all[c0:c0 + args.eval_batch]
                sp = torch.full((len(idx),), self_port, device=idx.device, dtype=torch.long)
                win = DT.persp(DT.gather(blk.R, idx, -(hist - 1), 1), sp).to(args.device)
                with _ac(args):
                    outs = model(DT.apply_regime(win, args.regime), blk.stage[idx].to(args.device), hide)
                n_fwd += len(idx)
                for hi, h in enumerate(model.horizons):
                    res[h]["bits"].append(outs[0][:, hi].float())
                    for key, o in (("st", outs[1][:, hi]), ("cs", outs[2][:, hi])):
                        L = Fn.log_softmax(o.float(), -1)
                        res[h][key].append(L)
            row0 = _true_rows(blk, g, f, 0)[:, p]
            for h in model.horizons:
                rowh = _true_rows(blk, g, f, h)[:, p]
                bt = row0_bits(rowh)
                b0 = row0_bits(row0)
                st_t = rec.V.stick(rowh[:, E.CTRL0 + 8], rowh[:, E.CTRL0 + 9])
                cs_t = rec.V.cstick(rowh[:, E.CTRL0 + 10], rowh[:, E.CTRL0 + 11])
                st_0 = rec.V.stick(row0[:, E.CTRL0 + 8], row0[:, E.CTRL0 + 9])
                cs_0 = rec.V.cstick(row0[:, E.CTRL0 + 10], row0[:, E.CTRL0 + 11])
                logit = _np(torch.cat(res[h]["bits"]))
                p1 = 1 / (1 + np.exp(-logit))
                bit_nll = M.bernoulli_nll(p1, bt.astype(bool))
                for i, b in enumerate(C.BUTTON_NAMES):
                    pred = (p1[:, i] > 0.5).astype(np.int64)
                    masks = {"all": np.ones(len(f), bool), "change": bt[:, i] != b0[:, i]}
                    rec.put(name, "q", f"btn_{b}", h, masks, pred, bt[:, i], gid, bit_nll[:, i])
                code_t = (bt * (1 << np.arange(8))).sum(1)
                code_p = ((p1 > 0.5) * (1 << np.arange(8))).sum(1)
                rec.put(name, "q", "buttons", h, {"all": np.ones(len(f), bool), "change": (bt != b0).any(1)},
                        code_p, code_t, gid, bit_nll.sum(1))
                for comp, key, yt, y0 in (("stick", "st", st_t, st_0), ("cstick", "cs", cs_t, cs_0)):
                    L = _np(torch.cat(res[h][key]))
                    nll = -L[np.arange(len(f)), yt]
                    rec.put(name, "q", comp, h, {"all": np.ones(len(f), bool), "change": yt != y0}, L.argmax(-1),
                            yt, gid, nll)
    model.train()
    return dict(eval_seconds=time.time() - t0, eval_forward_samples=n_fwd)


def row0_bits(row):
    return row[:, E.CTRL0:E.CTRL0 + 8].astype(np.int64)


# ---------------------------------------------------------------- V̂
@torch.no_grad()
def eval_vhat(model, blk, rec, args, name, returns, floor_lin):
    """MSE/MAE frente a suelos (media de train = 0 por simetría de suma cero; lineal en Δstocks, Δpercent).
    Además R², Spearman y error de calibración por deciles (ECE de regresión) en eval_info."""
    model.eval()
    hist = model.hist
    hide = args.regime == "I_human"
    preds, trues, lins, gids = [], [], [], []
    t0 = time.time()
    for g, f in eval_games(blk):
        gid = g["sha1"][:10]
        idx_all = torch.as_tensor(g["lstart"] + f, device=blk.R.device)
        for p in range(2):
            out = []
            for c0 in range(0, len(f), args.eval_batch):
                idx = idx_all[c0:c0 + args.eval_batch]
                sp = torch.full((len(idx),), p, device=idx.device, dtype=torch.long)
                win = DT.persp(DT.gather(blk.R, idx, -(hist - 1), 1), sp).to(args.device)
                with _ac(args):
                    out.append(model(DT.apply_regime(win, args.regime), blk.stage[idx].to(args.device), hide).float())
            pr = _np(torch.cat(out))
            sign = 1.0 if p == 0 else -1.0
            tr = sign * _np(returns[idx_all])
            rows = _true_rows(blk, g, f, 0)
            lin = floor_lin(rows, p)
            masks = {"all": np.ones(len(f), bool)}
            rec.put(name, "vhat", "return", 0, masks, pr, tr, gid, kind="cont")
            rec.put("vhat_mean", "vhat", "return", 0, masks, np.zeros_like(tr), tr, gid, kind="cont")
            rec.put("vhat_lin", "vhat", "return", 0, masks, lin, tr, gid, kind="cont")
            preds.append(pr)
            trues.append(tr)
            lins.append(lin)
            gids += [gid] * len(f)
    P, T, L = np.concatenate(preds), np.concatenate(trues), np.concatenate(lins)
    model.train()
    return dict(eval_seconds=time.time() - t0, vhat_stats=dict(model=reg_stats(P, T), lin=reg_stats(L, T)))


def reg_stats(p, t, n_bins=10):
    def rank(x):
        r = np.empty(len(x))
        r[np.argsort(x, kind="stable")] = np.arange(len(x))
        return r
    spear = float(np.corrcoef(rank(p), rank(t))[0, 1])     # Spearman (sin corrección de empates; sin scipy)
    r2 = 1 - np.mean((p - t) ** 2) / max(np.var(t), 1e-12)
    q = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, n_bins - 1)
    ece = sum(abs(p[b == i].mean() - t[b == i].mean()) * (b == i).mean() for i in range(n_bins) if (b == i).any())
    return dict(r2=float(r2), spearman=spear, ece_deciles=float(ece),
                mse=float(np.mean((p - t) ** 2)), n=int(len(p)))


# ---------------------------------------------------------------- W1-L
def w1l_decode_rows(model, z, last_rows, V, mu, sd, parts=None):
    """Partes del decodificador -> filas crudas (campos de E0) en el último frame de cada bloque."""
    parts = model.decode(z) if parts is None else parts
    new = last_rows.clone()
    new[..., :12] = parts[-1].float() * sd + mu
    aid = V.act_ids[parts[0].argmax(-1)]
    new[..., E.I_ACT] = torch.where(aid >= 0, aid, last_rows[..., E.I_ACT])
    for (nm, col, k, off), o in zip(MD.MODEL_DISC, parts[1:-1]):
        new[..., col] = (o.argmax(-1) - off).to(new.dtype)
    return new


@torch.no_grad()
def eval_w1l(model, blk, V, rec, args, name="w1l"):
    model.eval()
    k, nb = model.k, model.nb
    hist = nb * k
    hs = [h for h in E.H_DYN if h % k == 0]
    F = max(hs) // k
    variants = [v for v in args.eval_variants if v in SYM_VARIANTS + ("unk_opp", "present_persist")]
    mu, sd = model.enc.feat.mu, model.enc.feat.sd
    gshuf = np.random.default_rng(1000 + args.seed)
    lat_err = {h: [0.0, 0] for h in hs}
    t0, n_fwd = time.time(), 0
    for g, f in eval_games(blk):
        idx_all = torch.as_tensor(g["lstart"] + f, device=blk.R.device)
        for var in variants:
            asym = var in ASYM_VARIANTS
            for p in ((0, 1) if asym else (0,)):
                preds = {h: [] for h in hs}
                nlls = {h: [] for h in hs}
                action_classes = {h: [] for h in hs}
                for c0 in range(0, len(f), args.eval_batch):
                    idx = idx_all[c0:c0 + args.eval_batch]
                    B = len(idx)
                    sp = torch.full((B,), p, device=idx.device, dtype=torch.long)
                    rows = DT.persp(DT.gather(blk.R, idx, -(hist - 1), 1 + F * k), sp).to(args.device)
                    stage = blk.stage[idx].to(args.device)
                    win0 = rows[:, :hist]
                    fut = rows[:, hist:, :, E.CTRL0:E.CTRL0 + E.N_CTRL]
                    perm = torch.from_numpy(gshuf.permutation(B)).to(args.device)
                    u_fut = _variant_ctrl(var, fut, win0, perm)                       # [B, F*k, 2, 15]
                    hist_acts = MD.ctrl_raw_vis(win0[:, k:], args.regime == "I_human")
                    tacts = torch.cat([hist_acts, u_fut], 1).reshape(B, nb - 1 + F, k, 2, MD.CTRL_DIM)
                    with _ac(args):
                        _, z_all = model.enc(MD.to_blocks(rows, k), stage)
                        z = z_all[:, :nb]
                        zf = model.rollout(z, tacts, F)
                        z_true = z_all[:, nb:]
                    n_fwd += B * F
                    last = win0[:, -1]
                    for h in hs:
                        j = h // k - 1
                        parts = model.decode(zf[:, j])
                        new = w1l_decode_rows(model, zf[:, j], last, V, mu, sd, parts=parts)
                        new[..., E.CTRL0:E.CTRL0 + E.N_CTRL] = rows[:, hist + h - 1, :, E.CTRL0:E.CTRL0 + E.N_CTRL]
                        preds[h].append(DT.persp(new, sp))
                        ai = parts[0].argmax(-1)
                        action_classes[h].append(DT.persp(ai[..., None], sp)[..., 0])
                        ya = V.act(rows[:, hist + h - 1, :, E.I_ACT]).clamp(max=model.n_act - 1)
                        nl = Fn.cross_entropy(parts[0].float().permute(0, 2, 1), ya, reduction="none")
                        nlls[h].append(DT.persp(nl[..., None], sp)[..., 0])
                        if var == "oracle_u":
                            lat_err[h][0] += float((zf[:, j].float() - z_true[:, j].float()).pow(2).mean(-1).sum())
                            lat_err[h][1] += B
                for h in hs:
                    tags = {p: "self", 1 - p: "opp"} if asym else None
                    rec.dyn(f"{name}_{var}", g, f, h, _np(torch.cat(preds[h])), _true_rows(blk, g, f, h),
                            tag_ports=tags, nll_action=_np(torch.cat(nlls[h])),
                            action_pred_classes=_np(torch.cat(action_classes[h])).astype(np.int64, copy=False))
    model.train()
    return dict(eval_seconds=time.time() - t0, eval_forward_samples=n_fwd,
                latent_mse_oracle={h: (s / n if n else None) for h, (s, n) in lat_err.items()})


def _ac(args):
    if args.precision == "bf16" and str(args.device).startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cuda" if str(args.device).startswith("cuda") else "cpu", enabled=False)
