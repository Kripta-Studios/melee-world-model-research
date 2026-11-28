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
import predictability_e1 as PE  # noqa: E402  (context_codes de la tabla por puerto de RELIABILITY)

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

    def __init__(self, games_views, hs, commit=PRD.COMMIT, min_n=PRD.MIN_N, chunk_pairs=1 << 20, per_port=False,
                 actions=None):
        """per_port=False (por defecto, comportamiento histórico): una tabla que junta los dos puertos.
        per_port=True (q_route, 02 §5): una `MechPortTable` por (h, puerto), idéntica a
        `predictability_e1.fit_port` (la de RELIABILITY), con conteos (contexto, acción) para p_T. Exige
        `actions` = vocabulario de acciones de train (vocab.json)."""
        self.commit, self.min_n, self.keys = commit, min_n, {}
        self.per_port, self.tables = bool(per_port), {}
        if self.per_port:
            if actions is None:
                raise ValueError("per_port=True exige el vocabulario de acciones de train")
            for h in hs:
                for p in (0, 1):
                    t = MechPortTable.fit(games_views, p, h, actions, commit, min_n)
                    self.tables[(h, p)] = t
                    self.keys[(h, p)] = t.committed_contexts()
            return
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
        if self.per_port:
            if (h, p) not in self.tables:
                return {}
            c = self.tables[(h, p)].lookup_view(v, p, f)["committed"]
        else:
            if h not in self.keys:
                return {}
            c = np.isin(self.ctx(v, p)[f], self.keys[h])
        return {"committed": c, "decision": ~c, "event_committed": ev & c, "event_decision": ev & ~c}


class MechPortTable:
    """Tabla mecánica de UN puerto a horizonte h, ajustada en train (02 §5). Reproduce exactamente
    `predictability_e1.fit_port` + `finalize_table` (contexto `context_codes` con índice de acción del vocabulario
    train, objetivos fuera de vocabulario excluidos, moda = menor índice en empates, comprometido si
    best_n >= 0,95·support y support >= 20, back-off a la acción actual y a la persistencia como `predict`) pero en
    forma dispersa y conservando los conteos n(c, a) para la tabla probabilística

        p_T(a | c) = (n(c, a) + α·p_marg(a)) / (n(c) + α),   α = 1 (suavizado de los suelos de E0),

    con p_marg = `metrics.smoothed_marginal` (α_marg = 0,5) de la acción en f+h en train sobre las n_act + 1 clases
    (vocabulario + OTHER). Las clases de salida son las de `data.Vocab`: índice de vocabulario, OTHER = n_act."""

    def __init__(self, a2i, n_act, pair_codes, pair_counts, action_counts, marg_counts, commit, min_n, h, port):
        self.a2i = a2i
        self.n_act, self.h, self.port, self.commit, self.min_n = int(n_act), int(h), int(port), commit, min_n
        self.pair_codes, self.pair_counts = pair_codes, pair_counts            # ordenados por código
        ctx = pair_codes // self.n_act
        act = pair_codes % self.n_act
        start = np.flatnonzero(np.r_[True, ctx[1:] != ctx[:-1]]) if len(ctx) else np.empty(0, np.int64)
        self.ukeys = ctx[start]
        self.pstart = start
        self.pend = np.r_[start[1:], len(ctx)].astype(np.int64)
        self.support = np.add.reduceat(pair_counts, start) if len(start) else np.empty(0, np.int64)
        self.best_n = np.maximum.reduceat(pair_counts, start) if len(start) else np.empty(0, np.int64)
        grp = np.repeat(np.arange(len(start)), self.pend - self.pstart)
        is_best = pair_counts == self.best_n[grp] if len(grp) else np.empty(0, bool)
        first = np.flatnonzero(is_best)
        _, pos = np.unique(grp[first], return_index=True)
        self.mode = act[first[pos]].astype(np.int64)                           # menor acción entre las modales
        self.valid = self.support >= min_n
        self.committed = self.valid & (self.best_n >= commit * self.support)
        self.action_mode = action_counts.argmax(axis=1).astype(np.int64)
        self.action_valid = action_counts.sum(axis=1) >= min_n
        self.marg_counts = marg_counts
        self.p_marg = M.smoothed_marginal(marg_counts, 0.5)                    # [n_act + 1]

    @classmethod
    def fit(cls, games_views, port, h, actions, commit=PRD.COMMIT, min_n=PRD.MIN_N):
        a2i = action_index(actions)
        n_act = len(actions)
        parts, action_counts = [], np.zeros(n_act * n_act, np.int64)
        marg = np.zeros(n_act + 1, np.int64)
        for view in games_views:
            trip = cls._triples(view, port, h, a2i)
            if trip is None:
                continue
            ctx, cur, true = trip
            ok = (ctx >= 0) & (true >= 0)
            codes, counts = np.unique(ctx[ok] * n_act + true[ok], return_counts=True)
            parts.append((codes, counts))
            ok_a = (cur >= 0) & (true >= 0)
            action_counts += np.bincount(cur[ok_a] * n_act + true[ok_a], minlength=n_act * n_act)
            marg += np.bincount(np.where(true >= 0, true, n_act), minlength=n_act + 1)
        if parts:
            codes = np.concatenate([c for c, _ in parts])
            counts = np.concatenate([n for _, n in parts])
            order = np.argsort(codes, kind="stable")
            codes, counts = codes[order], counts[order]
            st = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
            codes, counts = codes[st], np.add.reduceat(counts, st)
        else:
            codes, counts = np.empty(0, np.int64), np.empty(0, np.int64)
        return cls(a2i, n_act, codes.astype(np.int64), counts.astype(np.int64), action_counts.reshape(n_act, n_act),
                   marg, commit, min_n, h, port)

    @staticmethod
    def _triples(view, p, h, a2i):
        """(contexto en f, acción actual en f, acción en f+h) para f = 0..n-h-1, como `predictability_e1._game_arrays`."""
        n = len(view["action"])
        if n <= h:
            return None
        raw = np.asarray(view["action"][:, p])
        ctx = PE.context_codes(raw[:-h], np.asarray(view["action_frame"][:, p])[:-h],
                               np.asarray(view["airborne"][:, p])[:-h], np.asarray(view["hitlag_left"][:, p])[:-h],
                               np.asarray(view["hitstun_left"][:, p])[:-h], a2i)
        return ctx, a2i[raw[:-h].astype(np.int64)], a2i[raw[h:].astype(np.int64)]

    def committed_contexts(self) -> np.ndarray:
        return self.ukeys[self.committed]

    def context_at(self, v, p, f):
        f = np.asarray(f, np.int64)
        raw = np.asarray(v["action"][:, p])
        a2i = self.a2i
        ctx = PE.context_codes(raw[f], np.asarray(v["action_frame"][:, p])[f], np.asarray(v["airborne"][:, p])[f],
                               np.asarray(v["hitlag_left"][:, p])[f], np.asarray(v["hitstun_left"][:, p])[f], a2i)
        return ctx, a2i[raw[f].astype(np.int64)]

    def lookup(self, ctx, cur=None) -> dict:
        """Por ancla: valid (n >= 20), conf = best_n/support (NaN si no válido), mode, support, committed y, si se da
        la acción actual, el back-off de `predictability_e1.predict` (-1 = sin predicción)."""
        ctx = np.asarray(ctx, np.int64)
        n = len(ctx)
        if len(self.ukeys):
            i = np.clip(np.searchsorted(self.ukeys, ctx), 0, len(self.ukeys) - 1)
            found = (ctx >= 0) & (self.ukeys[i] == ctx)
            support = np.where(found, self.support[i], 0)
            valid = found & self.valid[i]
            committed = found & self.committed[i]
            mode = np.where(valid, self.mode[i], -1)
            conf = np.full(n, np.nan)
            conf[valid] = self.best_n[i][valid] / self.support[i][valid]
        else:
            i = np.zeros(n, np.int64)
            found = valid = committed = np.zeros(n, bool)
            support, mode, conf = np.zeros(n, np.int64), np.full(n, -1), np.full(n, np.nan)
        out = dict(found=found, valid=valid, conf=conf, mode=mode, support=support, committed=committed, idx=i)
        if cur is not None:
            cur = np.asarray(cur, np.int64)
            pred = cur.copy()
            ok = (cur >= 0) & (cur < self.n_act)
            use_a = ok & self.action_valid[np.clip(cur, 0, self.n_act - 1)]
            pred[use_a] = self.action_mode[cur[use_a]]
            pred[valid] = mode[valid]
            out["backoff"] = pred
        return out

    def lookup_view(self, v, p, f) -> dict:
        ctx, cur = self.context_at(v, p, f)
        return self.lookup(ctx, cur)

    def p_table(self, ctx, alpha=1.0) -> np.ndarray:
        """p_T(· | c) [n, n_act + 1] (02 §5). Contextos sin soporte en train -> p_marg."""
        lk = self.lookup(ctx)
        n_c = lk["support"].astype(np.float64)
        P = (alpha * self.p_marg[None, :]) / (n_c[:, None] + alpha)
        rows = np.flatnonzero(lk["found"])
        if len(rows):
            s, e = self.pstart[lk["idx"][rows]], self.pend[lk["idx"][rows]]
            ln = e - s
            r = np.repeat(rows, ln)
            j = np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln) + np.repeat(s, ln)
            P[r, self.pair_codes[j] % self.n_act] += self.pair_counts[j] / (n_c[r] + alpha)
        return P

    def p_table_view(self, v, p, f, alpha=1.0) -> np.ndarray:
        return self.p_table(self.context_at(v, p, f)[0], alpha)


def action_index(actions) -> np.ndarray:
    """Vocabulario de acciones de train -> tabla acción cruda (0..65535) -> índice (-1 fuera de vocabulario)."""
    actions = [int(a) for a in actions]
    if actions != sorted(set(actions)) or not actions:
        raise ValueError("el vocabulario de acciones de train debe ser no vacío, ordenado y sin repetidos")
    a2i = np.full(1 << 16, -1, np.int64)
    a2i[actions] = np.arange(len(actions))
    return a2i


ASYM_VARIANTS = ("unk_opp", "present_persist", "present_q")
# Variantes del predictor directo con q (02 §4.2): Q-OPEN-SEQ (K cadenas de q-seq) y Q-HOLD (una muestra de q-ctrl
# h=1 mantenida). `present_q` en --eval-variants de un brazo directo se interpreta como present_qseq.
DIRECT_Q_VARIANTS = ("present_qseq", "present_qhold")
QSEQ_SEED = 20261121          # RNG de muestreo de q en evaluación (02 §4.1; 06 §4.5)
PG_FIELDS = set(FL.PER_GAME_FIELDS) | {"return", "chain", "chain_step"}
PG_SUBSETS = set(FL.PER_GAME_SUBSETS) | {"committed", "decision", "event_committed", "event_decision",
                                         "ev_action_change_decision"}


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
def qseq_seed(sha1: str, persp: int) -> int:
    """Semilla del muestreo de q por (partida, perspectiva): 20261121 mezclada con el sha1, para que una evaluación
    reanudable o con anclas distintas reproduzca exactamente las mismas cadenas de cada partida."""
    return (QSEQ_SEED * 1_000_003 + int(sha1[:12], 16) * 2 + int(persp)) % (2 ** 62)


def direct_u_seq_with_rival(u_oracle: torch.Tensor, riv: torch.Tensor, K: int) -> torch.Tensor:
    """u_seq de `W0SDirect` con u^yo reales y u^riv de una hipótesis del rival (02 §4.1).

    u_oracle [B, h_max, 2, 15] (variante oracle_u, ranura 0 = yo); riv [B·K, L, 14] (cadenas, K contiguas por
    muestra) o [B·K, 14] (Q-HOLD: un mando mantenido). -> [B·K, h_max, 2, 15] con la ranura 0 intacta, la ranura 1 =
    hipótesis con visibilidad 1. Si L < h_max, los pasos > L repiten el último mando de la cadena; por causalidad de
    la GRU no afectan a ninguna cabeza h <= L, y `eval_direct` solo registra h <= L."""
    u = u_oracle.repeat_interleave(K, 0).clone()
    hmax = u.shape[1]
    if riv.dim() == 2:
        riv = riv[:, None].expand(-1, hmax, -1)
    L = min(riv.shape[1], hmax)
    u[:, :L, 1, :14] = riv[:, :L].to(u.dtype)
    if L < hmax:
        u[:, L:, 1, :14] = riv[:, L - 1:L].to(u.dtype)
    u[..., 1, 14] = 1
    return u


def mix_action_probs(logits: torch.Tensor, K: int) -> torch.Tensor:
    """Media de probabilidades sobre las K hipótesis (nunca se promedian estados; DESIGN §2.3).
    logits [B·K, 2, n_act] -> [B, 2, n_act]; cada fila suma 1."""
    return Fn.softmax(logits.float(), -1).reshape(-1, K, *logits.shape[1:]).mean(1)


def _direct_q_rival(q_model, var, win0, stage, q_hide, V, L, K, gen):
    """Hipótesis del rival para las variantes del directo con q (en perspectiva del ancla; ranura 1 = rival)."""
    if var == "present_qseq":
        return q_model.sample_chains(win0, stage, "I_human" if q_hide else "I_full", L - 1, K, gen)
    # Q-HOLD (02 §4.2): un muestreo de q-ctrl h=1 mantenido en todos los pasos, como el banco de latencia
    win_q = DT.apply_regime(win0, "I_human" if q_hide else "I_full").repeat_interleave(K, 0)
    return sample_q(q_model, win_q, stage.repeat_interleave(K, 0), V,
                    win_q[:, -1, 1, E.CTRL0:E.CTRL0 + E.N_CTRL], gen, q_hide)


@torch.no_grad()
def eval_direct(model, blk, V, rec, args, name="w0s_direct", q_model=None, q_hide=False):
    """Variantes de mandos del directo. Con `q_model` (02 §4.1–4.2) añade, solo desde las dos perspectivas:
    - present_qseq  u^yo reales y u^riv = K cadenas de q-seq en lazo abierto (Q-OPEN-SEQ); solo h <= q_seq_h;
    - present_qhold u^yo reales y u^riv = una muestra de q-ctrl h=1 mantenida (Q-HOLD, línea base degenerada).
    Las dos registran la esperanza sobre las K hipótesis (`_self`/`_opp`) y la acción como mezcla de probabilidades
    (`_mix_self`, `_mix_opp` y `_mix` con los dos puertos), igual que present_q de W0-S. `unk_opp` es el rival UNK."""
    model.eval()
    hist, hmax = model.hist, model.h_max
    hide = args.regime == "I_human"
    hs = [h for h in E.H_DYN if h in model.offsets]
    wanted = list(args.eval_variants)
    if "present_q" in wanted and "present_qseq" not in wanted:
        wanted.append("present_qseq")                    # alias para el brazo directo
    allowed = SYM_VARIANTS + ("unk_opp", "present_persist")
    if q_model is not None:
        allowed = allowed + tuple(v for v in DIRECT_Q_VARIANTS
                                  if v != "present_qseq" or getattr(q_model, "seq_h", 0))
    variants = [v for v in dict.fromkeys(wanted) if v in allowed]
    gshuf = np.random.default_rng(1000 + args.seed)
    t0, n_fwd = time.time(), 0
    for g, f in eval_games(blk):
        idx_all = torch.as_tensor(g["lstart"] + f, device=blk.R.device)
        for var in variants:
            asym = var in ASYM_VARIANTS + DIRECT_Q_VARIANTS
            withq = var in DIRECT_Q_VARIANTS
            K = args.K if withq else 1
            hs_v = [h for h in hs if var != "present_qseq" or h <= q_model.seq_h]
            if not hs_v:
                continue
            L = max(hs_v)
            for p in ((0, 1) if asym else (0,)):
                preds = {h: [] for h in hs_v}
                nlls = {h: [] for h in hs_v}
                action_classes = {h: [] for h in hs_v}
                mix = {h: [] for h in hs_v} if withq else None
                gen = model_generator(q_model, qseq_seed(g["sha1"], p)) if withq else None
                for c0 in range(0, len(f), args.eval_batch):
                    idx = idx_all[c0:c0 + args.eval_batch]
                    B = len(idx)
                    sp = torch.full((B,), p, device=idx.device, dtype=torch.long)
                    win0 = DT.persp(DT.gather(blk.R, idx, -(hist - 1), 1), sp).to(args.device)
                    fut = DT.persp(_future_ctrl(blk, idx, hmax), sp).to(args.device)
                    perm = torch.from_numpy(gshuf.permutation(B)).to(args.device)
                    stage = blk.stage[idx].to(args.device)
                    if withq:
                        riv = _direct_q_rival(q_model, var, win0, stage, q_hide, V, L, K, gen)
                        u_seq = direct_u_seq_with_rival(_variant_ctrl("oracle_u", fut, win0, perm), riv, K)
                        win, stage_k = win0.repeat_interleave(K, 0), stage.repeat_interleave(K, 0)
                    else:
                        u_seq = _variant_ctrl(var, fut, win0, perm)
                        win, stage_k = win0, stage
                    sp_k = sp.repeat_interleave(K, 0) if K > 1 else sp
                    with _ac(args):
                        parts = model(DT.apply_regime(win, args.regime), u_seq, stage_k, hide)
                    n_fwd += len(win)
                    last = win[:, -1]
                    for h in hs_v:
                        j = model.offsets.index(h)
                        pj = [x[:, j] for x in parts]
                        new = model.heads.next_raw(last, pj, u_seq[:, h - 1, :, :14], V, model.dsd_h[j])
                        preds[h].append(DT.persp(new, sp_k))
                        # La clase OTHER/UNK se conserva como predicción categórica. ``next_raw`` sustituye
                        # OTHER por la acción anterior para reconstruir una fila, lo que no debe inflar accuracy.
                        ai = pj[0].argmax(-1)
                        action_classes[h].append(DT.persp(ai[..., None], sp_k)[..., 0])
                        ya = V.act(DT.persp(blk.R[idx + h], sp)[..., E.I_ACT].to(args.device))
                        ya = ya.clamp(max=model.heads.n_act - 1)
                        if K > 1:
                            ya = ya.repeat_interleave(K, 0)
                        nl = Fn.cross_entropy(pj[0].float().permute(0, 2, 1), ya, reduction="none")
                        nlls[h].append(DT.persp(nl[..., None], sp_k)[..., 0])
                        if mix is not None:
                            mix[h].append(DT.persp(mix_action_probs(pj[0], K), sp))
                for h in hs_v:
                    P = _np(torch.cat(preds[h]))
                    Tt = np.repeat(_true_rows(blk, g, f, h), K, 0)
                    nl = _np(torch.cat(nlls[h]))
                    tags = {p: "self", 1 - p: "opp"} if asym else None
                    ac = _np(torch.cat(action_classes[h])).astype(np.int64, copy=False)
                    rec.dyn(f"{name}_{var}", g, f, h, P, Tt, K=K, nll_action=nl, tag_ports=tags,
                            action_pred_classes=ac)
                    if mix is not None:
                        _record_mix(rec, f"{name}_{var}", g, f, h, _np(torch.cat(mix[h])), p)
    model.train()
    return dict(eval_seconds=time.time() - t0, eval_forward_samples=n_fwd)


def _record_mix(rec, base, g, f, h, pm, p):
    """Filas `_mix_self`, `_mix_opp` y `_mix` (ambos puertos) de la acción como mezcla; mismo formato que W0-S."""
    v = g["view"]
    ya = rec.V.act(np.asarray(v["action"])[f + h].astype(np.int64))      # [n, 2] en orden de puertos
    ya = np.minimum(ya, pm.shape[-1] - 1)
    for q_port, tag in ((p, "self"), (1 - p, "opp")):
        masks = C.event_masks(v, q_port, f, h)
        pr = pm[:, q_port]
        nll = -np.log(np.clip(pr[np.arange(len(f)), ya[:, q_port]], 1e-12, 1))
        if rec.commit is not None:
            masks.update(rec.commit.masks(v, q_port, f, h, masks["event"]))
        for nm_ in (f"{base}_mix_{tag}", f"{base}_mix"):
            rec.put(nm_, "dyn", "action", h, masks, pr.argmax(-1), ya[:, q_port], g["sha1"][:10], nll)


# ---------------------------------------------------------------- q y BC (mismo códec y métricas que E0)
def _zone_masks(rec, g, p, f, h):
    """committed/decision del puerto p a horizonte h si el Recorder lleva tabla mecánica; {} en otro caso (q.json:
    sin tabla, así que sus filas no cambian)."""
    if rec.commit is None:
        return {}
    m = rec.commit.masks(g["view"], p, f, h, np.zeros(len(f), bool))
    return {k: m[k] for k in ("committed", "decision") if k in m}


@torch.no_grad()
def eval_ctrl(model, blk, V, rec, args, name, collect=None):
    """q: rival = ranura 1 (puerto p del rival -> yo = 1-p). BC: yo = ranura 0 (puerto p).
    Si el Recorder lleva tabla mecánica (q_route) añade los subconjuntos committed/decision del jugador predicho.
    `collect` (lista) recibe, por (partida, puerto, h), los arrays por ancla para M5 (02 §6.1): probabilidad de cada
    bit, confianza/acierto top-1 de stick y C-stick, NLL por componente y la zona de la tabla."""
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
                zones = _zone_masks(rec, g, p, f, h)
                for i, b in enumerate(C.BUTTON_NAMES):
                    pred = (p1[:, i] > 0.5).astype(np.int64)
                    masks = {"all": np.ones(len(f), bool), "change": bt[:, i] != b0[:, i], **zones}
                    rec.put(name, "q", f"btn_{b}", h, masks, pred, bt[:, i], gid, bit_nll[:, i])
                code_t = (bt * (1 << np.arange(8))).sum(1)
                code_p = ((p1 > 0.5) * (1 << np.arange(8))).sum(1)
                rec.put(name, "q", "buttons", h, {"all": np.ones(len(f), bool), "change": (bt != b0).any(1),
                                                  **zones},
                        code_p, code_t, gid, bit_nll.sum(1))
                comp_out = {}
                for comp, key, yt, y0 in (("stick", "st", st_t, st_0), ("cstick", "cs", cs_t, cs_0)):
                    L = _np(torch.cat(res[h][key]))
                    nll = -L[np.arange(len(f)), yt]
                    rec.put(name, "q", comp, h, {"all": np.ones(len(f), bool), "change": yt != y0, **zones},
                            L.argmax(-1), yt, gid, nll)
                    comp_out[comp] = (np.exp(L.max(-1)), L.argmax(-1) == yt, nll)
                if collect is not None:
                    n = len(f)
                    collect.append(dict(
                        sha1=np.array([g["sha1"]] * n), port=np.full(n, p), h=np.full(n, h), f=np.asarray(f),
                        regime=np.array([args.regime] * n), p_bits=p1.astype(np.float32), y_bits=bt.astype(np.int8),
                        bit_nll=bit_nll.sum(1), st_conf=comp_out["stick"][0], st_correct=comp_out["stick"][1],
                        st_nll=comp_out["stick"][2], cs_conf=comp_out["cstick"][0],
                        cs_correct=comp_out["cstick"][1], cs_nll=comp_out["cstick"][2],
                        table_committed=zones.get("committed", np.zeros(n, bool)),
                        has_table=np.full(n, "committed" in zones)))
    model.train()
    return dict(eval_seconds=time.time() - t0, eval_forward_samples=n_fwd)


def row0_bits(row):
    return row[:, E.CTRL0:E.CTRL0 + 8].astype(np.int64)


# ---------------------------------------------------------------- q_route: q-act (M3) y cadena (M2), 02 §6
def guard_eval_games(games, opening_path=None):
    """Guarda anti-test de las evaluaciones de q_route (T11): rechaza cualquier partida cuyo split recalculado no sea
    train/val y cualquier evaluación posterior a la apertura del test independiente."""
    E.assert_test_unopened(opening_path)
    E.assert_split_allowed([dict(sha1=g["sha1"], split=g["split"]) for g in games])


def _half(sha1):
    return E.val_half(sha1) if E.expected_split(sha1) == "val" else ""


def _stats_from_probs(P, y):
    """(conf, pred, correct, nll, brier) de probabilidades [n, C] frente a clases verdaderas y [n]."""
    n = len(y)
    pred = P.argmax(1)
    oh = np.zeros_like(P)
    oh[np.arange(n), y] = 1
    return (P.max(1), pred, pred == y, -np.log(np.clip(P[np.arange(n), y], 1e-12, 1)),
            ((P - oh) ** 2).sum(1))


@torch.no_grad()
def q_action_records(model, blk, V, regime, device, table=None, games_f=None, batch=4096, keep_probs=False,
                     opening_path=None):
    """Registros por ancla de q-act y, si se da `table` (CommitTable per_port), de la tabla mecánica, p_T y el
    híbrido H-GATE (02 §5) sobre EXACTAMENTE las mismas anclas, partida, puerto y h.

    games_f: iterable de (g, f) con g de `blk.games` (necesita la vista: Block(keep_view=True)) y f anclas locales
    con f >= hist-1 y f+max(act_h) dentro de la partida; por defecto `eval_games(blk)`. El evaluador focal pasa
    aquí sus 256 anclas por partida. Devuelve una lista de dicts de arrays (uno por partida, puerto rival y h)."""
    guard_eval_games(blk.games, opening_path)
    assert model.act_h, "q_action_records exige q-act"
    model.eval()
    hide = regime == "I_human"
    a_lut = V.a_lut.cpu().numpy()
    out = []
    for g, f in (games_f if games_f is not None else eval_games(blk)):
        v = g["view"]
        f = np.asarray(f, np.int64)
        if not len(f):
            continue
        assert f.min() >= model.hist - 1 and f.max() + max(model.act_h) < g["n"], "anclas fuera de la partida"
        idx_all = torch.as_tensor(g["lstart"] + f, device=blk.R.device)
        for p in (0, 1):                              # p = puerto del rival predicho; la perspectiva es 1 - p
            probs = {h: [] for h in model.act_h}
            for c0 in range(0, len(f), batch):
                idx = idx_all[c0:c0 + batch]
                sp = torch.full((len(idx),), 1 - p, device=idx.device, dtype=torch.long)
                win = MD.hide_rival_ctrl_rows(DT.persp(DT.gather(blk.R, idx, -(model.hist - 1), 1), sp)
                                              .to(device), hide)
                with torch.autocast(device_type=win.device.type, enabled=False):
                    r = model.forward_route(win, blk.stage[idx].to(device), hide)
                pa = Fn.softmax(r["act"].float(), -1)
                for j, h in enumerate(model.act_h):
                    probs[h].append(pa[:, j])
            for h in model.act_h:
                P = _np(torch.cat(probs[h])).astype(np.float64)
                y = np.minimum(a_lut[np.asarray(v["action"])[f + h, p].astype(np.int64)], P.shape[1] - 1)
                conf, pred, correct, nll, brier = _stats_from_probs(P, y)
                n = len(f)
                d = dict(sha1=np.array([g["sha1"]] * n), half=np.array([_half(g["sha1"])] * n),
                         port=np.full(n, p), h=np.full(n, h), f=f, regime=np.array([regime] * n), true=y,
                         true_known=y < P.shape[1] - 1, conf=conf, pred=pred, correct=correct, nll=nll, brier=brier,
                         ev_action_change=C.event_masks(v, p, f, h)["ev_action_change"])
                if keep_probs:
                    d["probs"] = P.astype(np.float32)
                if table is not None and (h, p) in getattr(table, "tables", {}):
                    t = table.tables[(h, p)]
                    lk = t.lookup_view(v, p, f)
                    PT = t.p_table_view(v, p, f)
                    assert PT.shape == P.shape, (PT.shape, P.shape)
                    pt = _stats_from_probs(PT, y)
                    PH = np.where(lk["committed"][:, None], PT, P)             # H-GATE
                    ph = _stats_from_probs(PH, y)
                    d.update(table_valid=lk["valid"], table_conf=lk["conf"], table_support=lk["support"],
                             table_pred=lk["mode"], table_correct=lk["valid"] & (lk["mode"] == y),
                             table_committed=lk["committed"], backoff_pred=lk["backoff"],
                             backoff_correct=lk["backoff"] == y,
                             ptab_conf=pt[0], ptab_pred=pt[1], ptab_correct=pt[2], ptab_nll=pt[3], ptab_brier=pt[4],
                             hyb_conf=ph[0], hyb_pred=ph[1], hyb_correct=ph[2], hyb_nll=ph[3], hyb_brier=ph[4])
                out.append(d)
    model.train()
    return out


@torch.no_grad()
def eval_q_action(model, blk, V, rec, args, name, table=None, collect=None, opening_path=None):
    """M3 (02 §6.1): filas de la acción del rival a h ∈ act_h para q-act y, con tabla, para la tabla mecánica, su
    back-off, p_T y H-GATE, todas sobre las mismas anclas. Subconjuntos: all, ev_action_change y, con tabla,
    committed, decision y ev_action_change_decision. `collect` recibe los registros por ancla (para q_riskcov)."""
    t0 = time.time()
    recs = q_action_records(model, blk, V, args.regime, args.device, table, batch=args.eval_batch,
                            opening_path=opening_path)
    for d in recs:
        n, h, gid = len(d["f"]), int(d["h"][0]), d["sha1"][0][:10]
        masks = {"all": np.ones(n, bool), "ev_action_change": d["ev_action_change"]}
        if "table_committed" in d:
            c = d["table_committed"]
            masks.update(committed=c, decision=~c, ev_action_change_decision=d["ev_action_change"] & ~c)
        rec.put(f"{name}_qact", "q_act", "action", h, masks, d["pred"], d["true"], gid, d["nll"])
        if "table_committed" in d:
            rec.put(f"{name}_mech_table", "q_act", "action", h, masks, d["table_pred"], d["true"], gid)
            rec.put(f"{name}_mech_backoff", "q_act", "action", h, masks, d["backoff_pred"], d["true"], gid)
            rec.put(f"{name}_ptab", "q_act", "action", h, masks, d["ptab_pred"], d["true"], gid, d["ptab_nll"])
            rec.put(f"{name}_hybrid_gate", "q_act", "action", h, masks, d["hyb_pred"], d["true"], gid, d["hyb_nll"])
    if collect is not None:
        collect.extend(recs)
    return dict(eval_seconds=time.time() - t0, n_records=int(sum(len(d["f"]) for d in recs)))


@torch.no_grad()
def q_chain_records(model, blk, V, regime, device, Ds=(6, 12, 18), games_f=None, batch=4096, tf_h1=True,
                    opening_path=None):
    """M2 (02 §6.1) por ancla y puerto rival: NLL por paso de la cadena real u^riv_{f+1..f+L}, L = max(D)+1,
    (a) bajo q-seq en lazo abierto (solo historia <= f; teacher forcing sobre su propia cadena) y (b) bajo q-ctrl
    h=1 en TF sobre ventanas REALES desplazadas k-1 frames (§9.2; usa estados f+1..f+k-1). Además, si el stick
    top-1 acierta en cada paso. -> lista de dicts con seq_nll/tf_nll/seq_st_ok/tf_st_ok [n, L]."""
    guard_eval_games(blk.games, opening_path)
    L = max(Ds) + 1
    assert model.seq_h >= L, (model.seq_h, L)
    model.eval()
    hide = regime == "I_human"
    hist = model.hist
    out = []
    for g, f in (games_f if games_f is not None else eval_games(blk)):
        f = np.asarray(f, np.int64)
        if not len(f):
            continue
        assert f.min() >= hist - 1 and f.max() + L < g["n"], "anclas fuera de la partida"
        idx_all = torch.as_tensor(g["lstart"] + f, device=blk.R.device)
        for p in (0, 1):
            acc = {k: [] for k in ("seq_nll", "seq_st_ok", "tf_nll", "tf_st_ok")}
            for c0 in range(0, len(f), batch):
                idx = idx_all[c0:c0 + batch]
                sp = torch.full((len(idx),), 1 - p, device=idx.device, dtype=torch.long)
                rows = DT.persp(DT.gather(blk.R, idx, -(hist - 1), 1 + L), sp).to(device)
                stage = blk.stage[idx].to(device)
                u_true = rows[:, hist:hist + L, 1, E.CTRL0:E.CTRL0 + E.N_CTRL]
                st_true = V.stick(u_true[..., 8], u_true[..., 9])
                with torch.autocast(device_type=rows.device.type, enabled=False):
                    win, hd, r = model._route_inputs(rows[:, :hist], stage, hide)
                    u0, vis0 = model.rival_u0(win, hd)
                    bits, st, cs = model.seq.logits(r["c"], u_true, u0, vis0)
                    acc["seq_nll"].append(MD.ctrl_step_nll(bits, st, cs, u_true, V))
                    acc["seq_st_ok"].append(st.argmax(-1) == st_true)
                    if tf_h1:
                        hi = model.horizons.index(1)
                        nl, ok = [], []
                        for k in range(1, L + 1):
                            w = DT.apply_regime(rows[:, k - 1:k - 1 + hist], regime)
                            o = model(w, stage, hide)
                            nl.append(MD.ctrl_step_nll(o[0][:, hi], o[1][:, hi], o[2][:, hi], u_true[:, k - 1], V))
                            ok.append(o[1][:, hi].argmax(-1) == st_true[:, k - 1])
                        acc["tf_nll"].append(torch.stack(nl, 1))
                        acc["tf_st_ok"].append(torch.stack(ok, 1))
            n = len(f)
            d = dict(sha1=np.array([g["sha1"]] * n), half=np.array([_half(g["sha1"])] * n), port=np.full(n, p),
                     f=f, regime=np.array([regime] * n))
            for k, v in acc.items():
                if v:
                    d[k] = _np(torch.cat(v)) if k.endswith("nll") else torch.cat(v).cpu().numpy()
            out.append(d)
    model.train()
    return out


@torch.no_grad()
def eval_q_chain(model, blk, V, rec, args, name, table=None, Ds=(6, 12, 18), tf_h1=True, collect=None,
                 opening_path=None):
    """Filas M2: field 'chain' (NLL_seq(D) = Σ_{k=1}^{D+1} ℓ_ctrl(k)) y 'chain_step' (la misma / (D+1)), con
    h = D+1, para `_qseq` (lazo abierto) y `_qctrl_h1_tf` (TF). acc = fracción de anclas con el stick top-1 correcto
    en los D+1 pasos. Subconjuntos all y, con tabla, committed/decision del rival en f+D+1."""
    t0 = time.time()
    Ds = [D for D in Ds if D + 1 <= model.seq_h]
    recs = q_chain_records(model, blk, V, args.regime, args.device, Ds, batch=args.eval_batch, tf_h1=tf_h1,
                           opening_path=opening_path)
    views = {g["sha1"]: g for g in blk.games}
    summ = {}
    for d in recs:
        n, gid, p = len(d["f"]), d["sha1"][0][:10], int(d["port"][0])
        g = views[d["sha1"][0]]
        for D in Ds:
            k = D + 1
            masks = {"all": np.ones(n, bool), **_zone_masks(rec, g, p, d["f"], k)}
            for suffix, nk, ok in (("qseq", "seq_nll", "seq_st_ok"), ("qctrl_h1_tf", "tf_nll", "tf_st_ok")):
                if nk not in d:
                    continue
                chain = d[nk][:, :k].sum(1)
                allok = d[ok][:, :k].all(1).astype(np.int64)
                ones = np.ones(n, np.int64)
                rec.put(f"{name}_{suffix}", "q_seq", "chain", k, masks, allok, ones, gid, chain)
                rec.put(f"{name}_{suffix}", "q_seq", "chain_step", k, masks, allok, ones, gid, chain / k)
                s = summ.setdefault(f"{suffix}_D{D}", [0.0, 0])
                s[0] += float(chain.sum())
                s[1] += n
    if collect is not None:
        collect.extend(recs)
    return dict(eval_seconds=time.time() - t0,
                mean_chain_nll={k: (s / c if c else None) for k, (s, c) in summ.items()})


def save_records(path, records):
    """Concatena registros por ancla (dicts de arrays con las mismas claves) en un .npz comprimido."""
    if not records:
        return
    keys = list(records[0])
    if any(list(r) != keys for r in records):
        raise ValueError("registros con claves distintas")
    np.savez_compressed(path, **{k: np.concatenate([r[k] for r in records]) for k in keys})


def load_records(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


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
