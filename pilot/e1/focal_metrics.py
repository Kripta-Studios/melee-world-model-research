"""Métricas enchufables del evaluador focal (T-11) y reductores por partida.

Una **métrica** es una función pura registrada con ``@register``. Recibe un ``UnitContext`` (una partida, un
bloque de anclas, los modelos ya cargados y verificados, el vocabulario y un generador sembrado por unidad) y
devuelve un diccionario de arrays 1-D de la misma longitud en formato largo: una fila por
(ancla, puerto/ranura, horizonte). No escribe ficheros, no toca estado global y no lee nada fuera de su
partida: todas las ventanas pasan por ``UnitContext.rows``, que comprueba que la historia y el horizonte quedan
dentro de la partida y por debajo del ``h_max`` del plan (anti-fuga).

Un **reductor** convierte las filas de todas las unidades de una evaluación en registros por partida:
``mean`` (valor medio y n) o ``rc`` (conteos acierto/seleccionadas/denominador por umbral). La agregación
(``focal_aggregate.py``) solo ve registros, así que una métrica nueva solo tiene que declarar qué reductor usa
(o registrar el suyo). Ver ``pilot/e1/FOCAL_EVAL.md``.

Las métricas implementadas reproducen, operación a operación, las de ``cal_checkpoint_eval.py``
(q-ctrl h7/h13, W0-S-AR ``oracle_u`` y ``present_q`` mezcla K=8, W1-L ``oracle_u``) y las de
``evaluate.eval_direct`` (W0SDirect, acción), más la tabla mecánica de ``predictability_reliability`` recalculada
sobre las mismas anclas.
"""
from __future__ import annotations

import dataclasses
import os
import sys
from collections import defaultdict
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import e1common as E  # noqa: E402
import data as DT  # noqa: E402
import models as MD  # noqa: E402
import predictability_e1 as P  # noqa: E402
import focal_common as FC  # noqa: E402

C = DT.C


# ---------------------------------------------------------------- registro
@dataclasses.dataclass(frozen=True)
class MetricSpec:
    name: str
    version: str
    fn: Callable                      # fn(ctx) -> dict[str, np.ndarray]
    roles: tuple                      # papeles de checkpoint que necesita, p. ej. ("model",) o ("model", "q")
    lookahead: Callable               # lookahead(params) -> h máximo leído tras el ancla
    reducers: tuple                   # nombres de reductores que se aplican a sus filas
    plan_fn: Callable | None = None   # variante de alcance «plan» (solo modo heredado de present_q)
    needs_tables: bool = False        # True si necesita la tabla mecánica ajustada en train

    def scope(self, params: dict) -> str:
        return "plan" if (self.plan_fn is not None and params.get("rng_mode") == "legacy_stream") else "game"


METRICS: dict[str, MetricSpec] = {}
REDUCERS: dict[str, Callable] = {}


def register(name: str, *, version: str, roles: tuple, lookahead: Callable, reducers: tuple,
             needs_tables: bool = False):
    """Decorador para registrar una métrica. El nombre y la versión entran en el plan y en su hash."""
    def deco(fn):
        if name in METRICS:
            raise ValueError(f"métrica duplicada: {name}")
        METRICS[name] = MetricSpec(name, version, fn, tuple(roles), lookahead, tuple(reducers),
                                   needs_tables=needs_tables)
        return fn
    return deco


def register_plan_variant(name: str):
    """Asocia una variante de alcance «plan» a una métrica ya registrada (consume un único generador)."""
    def deco(fn):
        METRICS[name] = dataclasses.replace(METRICS[name], plan_fn=fn)
        return fn
    return deco


def register_reducer(name: str):
    def deco(fn):
        if name in REDUCERS:
            raise ValueError(f"reductor duplicado: {name}")
        REDUCERS[name] = fn
        return fn
    return deco


# ---------------------------------------------------------------- contexto de unidad
class LeakError(AssertionError):
    """Una métrica intentó leer fuera de la partida o más allá del h_max del plan."""


@dataclasses.dataclass
class UnitContext:
    game: dict                 # partida (sha1, n, stage, lstart=0, view)
    gi: int                    # índice de la partida en el plan
    blk: DT.Block              # Block de UNA partida, en CPU
    f: np.ndarray              # anclas locales del bloque (int64, crecientes)
    models: dict               # papel -> modelo (eval, en ``device``)
    V: DT.Vocab                # vocabulario en ``device``
    device: str
    params: dict
    batch: int
    hist: int                  # historia del plan (16)
    h_max: int                 # horizonte máximo del plan (19 en la fase 1; 13 en el plan heredado)
    seed: int                  # semilla de la unidad
    tables: dict | None = None  # (h, puerto) -> tabla mecánica; "action_to_i" -> LUT

    def check(self, f: np.ndarray, lo: int, hi: int) -> None:
        """Exige filas f+lo .. f+hi-1 dentro de la partida, historia <= hist y horizonte <= h_max."""
        f = np.asarray(f)
        if lo < -(self.hist - 1) or hi - 1 > self.h_max:
            raise LeakError(f"ventana [{lo}, {hi}) fuera del plan (hist={self.hist}, h_max={self.h_max})")
        if len(f) and (int(f.min()) + lo < 0 or int(f.max()) + hi - 1 > int(self.game["n"]) - 1):
            raise LeakError(f"ventana [{lo}, {hi}) fuera de la partida {self.game['sha1'][:10]}")

    def rows(self, f: np.ndarray, lo: int, hi: int) -> torch.Tensor:
        """Filas R[f+k] para k ∈ [lo, hi) -> [B, hi-lo, 2, NC] en CPU (Block de una sola partida)."""
        self.check(f, lo, hi)
        idx = torch.as_tensor(self.game["lstart"] + np.asarray(f, dtype=np.int64))
        return DT.gather(self.blk.R, idx, lo, hi)

    def row(self, f: np.ndarray, k: int) -> torch.Tensor:
        self.check(f, k, k + 1)
        return self.blk.R[torch.as_tensor(self.game["lstart"] + np.asarray(f, dtype=np.int64) + k)]

    def stage(self, f: np.ndarray) -> torch.Tensor:
        return self.blk.stage[torch.as_tensor(self.game["lstart"] + np.asarray(f, dtype=np.int64))]

    def event(self, f: np.ndarray, port: int, h: int) -> np.ndarray:
        self.check(f, 0, h + 1)
        return np.asarray(C.event_masks(self.game["view"], port, np.asarray(f), h)["event"], dtype=bool)

    def model_device(self) -> torch.device:
        for m in self.models.values():
            return next(m.parameters()).device
        return torch.device(self.device)

    def gen(self, *tags) -> torch.Generator:
        """Generador en el dispositivo del modelo, sembrado solo con la unidad y las etiquetas (no con el orden)."""
        return torch.Generator(device=self.model_device()).manual_seed(FC.derive_seed(self.seed, *tags))


def _np(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().cpu().numpy() if x.is_floating_point() else x.detach().cpu().numpy()


def _chunks(f: np.ndarray, batch: int):
    for c0 in range(0, len(f), batch):
        yield f[c0:c0 + batch]


def _hide(params) -> tuple[str, bool]:
    regime = params.get("regime", "I_full")
    if regime not in ("I_full", "I_human"):
        raise ValueError(f"régimen desconocido: {regime}")
    return regime, regime == "I_human"


def _finish(cols: dict) -> dict:
    out = {}
    for k, parts in cols.items():
        out[k] = np.concatenate(parts) if parts else np.zeros(0)
    return out


def _action_cols(cols, logits: torch.Tensor, ya: torch.Tensor):
    """Para logits [B, n_act] y verdad [B]: NLL (CE en float32, como categorical_stats), argmax y acierto."""
    lf = logits.float()
    nll = Fn.cross_entropy(lf, ya, reduction="none")
    pred = lf.argmax(-1)
    cols["nll"].append(_np(nll).astype(np.float32))
    cols["pred"].append(_np(pred).astype(np.int32))
    cols["true"].append(_np(ya).astype(np.int32))
    cols["correct"].append(_np(pred == ya).astype(np.uint8))
    cols["pmax"].append(_np(Fn.softmax(lf, -1).max(-1).values).astype(np.float32))


# ---------------------------------------------------------------- q-ctrl (cal_checkpoint_eval.eval_q_checkpoint)
@register("q_ctrl", version="1", roles=("model",), reducers=("ctrl",),
          lookahead=lambda p: max(p.get("horizons", (7, 13))))
@torch.no_grad()
def q_ctrl(ctx: UnitContext) -> dict:
    """NLL del mando del rival en f+h (8 bits + stick + C-stick) por ancla y puerto predicho."""
    model, V, f = ctx.models["model"], ctx.V, ctx.f
    hs = list(ctx.params.get("horizons", (7, 13)))
    regime, hide = _hide(ctx.params)
    cols = defaultdict(list)
    for port in (0, 1):
        self_port = 1 - port
        for fb in _chunks(f, ctx.batch):
            sp = torch.full((len(fb),), self_port, dtype=torch.long)
            win = DT.persp(ctx.rows(fb, -(model.hist - 1), 1), sp).to(ctx.device)
            stage = ctx.stage(fb).to(ctx.device)
            outs = model(DT.apply_regime(win, regime), stage, hide)
            row0 = ctx.row(fb, 0)[:, port].to(ctx.device)
            for h in hs:
                hi = model.horizons.index(h)
                target = ctx.row(fb, h)[:, port].to(ctx.device)
                bits = target[:, E.CTRL0:E.CTRL0 + 8]
                st = V.stick(target[:, E.CTRL0 + 8], target[:, E.CTRL0 + 9])
                cs = V.cstick(target[:, E.CTRL0 + 10], target[:, E.CTRL0 + 11])
                nb = Fn.binary_cross_entropy_with_logits(outs[0][:, hi].float(), bits.float(),
                                                         reduction="none").sum(-1)
                ns = Fn.cross_entropy(outs[1][:, hi].float(), st, reduction="none")
                nc = Fn.cross_entropy(outs[2][:, hi].float(), cs, reduction="none")
                nll = nb
                nll = nll + ns          # mismo orden de suma que cal_checkpoint_eval (float32)
                nll = nll + nc
                st0 = V.stick(row0[:, E.CTRL0 + 8], row0[:, E.CTRL0 + 9])
                cs0 = V.cstick(row0[:, E.CTRL0 + 10], row0[:, E.CTRL0 + 11])
                chg = (bits != row0[:, E.CTRL0:E.CTRL0 + 8]).any(-1) | (st != st0) | (cs != cs0)
                pst = Fn.softmax(outs[1][:, hi].float(), -1)
                pcs = Fn.softmax(outs[2][:, hi].float(), -1)
                n = len(fb)
                cols["f"].append(fb.astype(np.int64))
                cols["port"].append(np.full(n, port, np.int8))
                cols["h"].append(np.full(n, h, np.int16))
                cols["nll_total"].append(_np(nll).astype(np.float32))
                cols["nll_bits"].append(_np(nb).astype(np.float32))
                cols["nll_stick"].append(_np(ns).astype(np.float32))
                cols["nll_cstick"].append(_np(nc).astype(np.float32))
                cols["bits_correct"].append(_np(((outs[0][:, hi].float() > 0) == (bits > 0.5)).sum(-1))
                                            .astype(np.int8))
                cols["stick_correct"].append(_np(pst.argmax(-1) == st).astype(np.uint8))
                cols["cstick_correct"].append(_np(pcs.argmax(-1) == cs).astype(np.uint8))
                cols["stick_pmax"].append(_np(pst.max(-1).values).astype(np.float32))
                cols["change"].append(_np(chg).astype(np.uint8))
    return _finish(cols)


# ---------------------------------------------------------------- W0-S-AR (eval_w0_checkpoint / eval_w0s)
def _variant_u(var: str, fut: torch.Tensor, win0: torch.Tensor) -> torch.Tensor:
    """Mandos futuros crudos [B, L, 2, 14] según la variante simétrica (oracle_u, persist_u)."""
    if var == "oracle_u":
        return fut
    if var == "persist_u":
        return win0[:, -1:, :, E.CTRL0:E.CTRL0 + E.N_CTRL].expand_as(fut).clone()
    raise ValueError(f"variante no soportada en el evaluador focal: {var}")


@register("w0s_ar", version="1", roles=("model",), reducers=("action",),
          lookahead=lambda p: max(p.get("horizons", (4, 8))))
@torch.no_grad()
def w0s_ar(ctx: UnitContext) -> dict:
    """Rollout autorregresivo de W0-S con mandos de ambos (oracle_u o persist_u); acción en f+h por puerto."""
    model, V, f = ctx.models["model"], ctx.V, ctx.f
    hs = list(ctx.params.get("horizons", (4, 8)))
    var = ctx.params.get("variant", "oracle_u")
    regime, hide = _hide(ctx.params)
    hmax = max(hs)
    cols = defaultdict(list)
    for fb in _chunks(f, ctx.batch):
        win = ctx.rows(fb, -(model.hist - 1), 1).to(ctx.device)
        fut = _variant_u(var, ctx.rows(fb, 1, hmax + 1)[..., E.CTRL0:E.CTRL0 + E.N_CTRL].to(ctx.device), win)
        stage = ctx.stage(fb).to(ctx.device)
        for k in range(1, hmax + 1):
            raw_u = fut[:, k - 1]
            u = torch.cat([raw_u, torch.ones_like(raw_u[..., :1])], -1)
            parts = model(DT.apply_regime(win, regime), u, stage, hide)
            if k in hs:
                target = ctx.row(fb, k).to(ctx.device)
                ya = V.act(target[..., E.I_ACT]).clamp(max=model.heads.n_act - 1)
                for port in (0, 1):
                    _action_cols(cols, parts[0][:, port], ya[:, port])
                    cols["f"].append(fb.astype(np.int64))
                    cols["port"].append(np.full(len(fb), port, np.int8))
                    cols["h"].append(np.full(len(fb), k, np.int16))
                    cols["event"].append(ctx.event(fb, port, k).astype(np.uint8))
            new = model.heads.next_raw(win[:, -1], parts, raw_u, V, model.dsd)
            win = torch.cat([win[:, 1:], new[:, None]], 1)
    return _finish(cols)


# ---------------------------------------------------------------- W0-S-AR present_q (eval_w0_present_q)
def _present_q_game(ctx: UnitContext, gen_for: Callable) -> dict:
    import evaluate as EV   # sample_q del código vigente (se importa tarde: otro agente edita evaluate.py)
    model, q_model, V, f = ctx.models["model"], ctx.models["q"], ctx.V, ctx.f
    hs = list(ctx.params.get("horizons", (4, 8)))
    K = int(ctx.params.get("K", 8))
    q_regime = ctx.params.get("q_regime", "I_full")
    q_hide = q_regime == "I_human"
    hmax = max(hs)
    cols = defaultdict(list)
    for p in (0, 1):
        gen = gen_for(p)
        for fb in _chunks(f, ctx.batch):
            sp = torch.full((len(fb),), p, dtype=torch.long)
            win0 = DT.persp(ctx.rows(fb, -(model.hist - 1), 1), sp).to(ctx.device)
            fut = DT.persp(ctx.rows(fb, 1, hmax + 1)[..., E.CTRL0:E.CTRL0 + E.N_CTRL], sp).to(ctx.device)
            win = win0.repeat_interleave(K, 0)
            stage = ctx.stage(fb).to(ctx.device).repeat_interleave(K, 0)
            for k in range(1, hmax + 1):
                raw_u = fut[:, k - 1].repeat_interleave(K, 0)
                u = torch.cat([raw_u, torch.ones_like(raw_u[..., :1])], -1)
                u[:, 1, :14] = EV.sample_q(q_model, DT.apply_regime(win, q_regime), stage, V,
                                           win[:, -1, 1, E.CTRL0:E.CTRL0 + E.N_CTRL], gen, q_hide)
                parts = model(win, u, stage, False)
                if k in hs:
                    pm = Fn.softmax(parts[0].float(), -1).reshape(len(fb), K, 2, -1).mean(1)
                    target = DT.persp(ctx.row(fb, k), sp).to(ctx.device)
                    ya = V.act(target[..., E.I_ACT]).clamp(max=model.heads.n_act - 1)
                    ev = np.stack([ctx.event(fb, q, k) for q in (0, 1)], 1)
                    if p == 1:
                        ev = ev[:, ::-1]
                    pred = pm.argmax(-1)
                    nll = -torch.log(pm.clamp_min(1e-12)).gather(-1, ya[..., None])[..., 0]
                    for slot in (0, 1):
                        n = len(fb)
                        cols["f"].append(fb.astype(np.int64))
                        cols["persp"].append(np.full(n, p, np.int8))
                        cols["slot"].append(np.full(n, slot, np.int8))
                        cols["port"].append(np.full(n, p if slot == 0 else 1 - p, np.int8))
                        cols["h"].append(np.full(n, k, np.int16))
                        cols["nll"].append(_np(nll[:, slot]).astype(np.float32))
                        cols["pred"].append(_np(pred[:, slot]).astype(np.int32))
                        cols["true"].append(_np(ya[:, slot]).astype(np.int32))
                        cols["correct"].append(_np(pred[:, slot] == ya[:, slot]).astype(np.uint8))
                        cols["pmax"].append(_np(pm[:, slot].max(-1).values).astype(np.float32))
                        cols["event"].append(np.ascontiguousarray(ev[:, slot]).astype(np.uint8))
                new = model.heads.next_raw(win[:, -1], parts, u[..., :14], V, model.dsd)
                win = torch.cat([win[:, 1:], new[:, None]], 1)
    return _finish(cols)


@register("w0s_present_q", version="1", roles=("model", "q"), reducers=("action",),
          lookahead=lambda p: max(p.get("horizons", (4, 8))))
@torch.no_grad()
def w0s_present_q(ctx: UnitContext) -> dict:
    """present_q: propios reales y rival muestreado de q (h=1) en bucle cerrado, K hipótesis, mezcla de
    probabilidades. Generador por (unidad, perspectiva): el resultado no depende del orden de proceso."""
    if ctx.params.get("rng_mode", "per_unit") != "per_unit":
        raise ValueError("el modo legacy_stream solo se ejecuta como unidad de alcance plan")
    return _present_q_game(ctx, lambda p: ctx.gen("present_q", "persp", p))


@register_plan_variant("w0s_present_q")
@torch.no_grad()
def w0s_present_q_legacy(ctxs: list) -> dict:
    """Modo heredado (solo para reproducir el exploratorio): UN generador con la semilla del plan, consumido en
    el orden de partidas del plan, como cal_checkpoint_eval.py L247. Depende del orden: 07 §2 E10."""
    gen = torch.Generator(device=ctxs[0].model_device()).manual_seed(int(ctxs[0].params.get("rng_seed",
                                                                                            FC.PROJECT_SEED)))
    out = defaultdict(list)
    for ctx in ctxs:
        rows = _present_q_game(ctx, lambda p: gen)
        rows["gi"] = np.full(len(rows["f"]), ctx.gi, np.int32)
        for k, v in rows.items():
            out[k].append(v)
    return _finish(out)


# ---------------------------------------------------------------- W1-L (eval_w1_checkpoint)
@register("w1l", version="1", roles=("model",), reducers=("action",),
          lookahead=lambda p: max(p.get("horizons", (4, 8))))
@torch.no_grad()
def w1l(ctx: UnitContext) -> dict:
    """W1-L oracle_u: rollout latente por bloques con mandos reales; acción decodificada en f+h (h múltiplo de k)."""
    model, V, f = ctx.models["model"], ctx.V, ctx.f
    hs = list(ctx.params.get("horizons", (4, 8)))
    _, hide = _hide(ctx.params)
    k, nb = model.k, model.nb
    if any(h % k for h in hs):
        raise ValueError(f"W1-L solo evalúa horizontes múltiplos de k={k}: {hs}")
    F = max(hs) // k
    hist = nb * k
    cols = defaultdict(list)
    for fb in _chunks(f, ctx.batch):
        seq = ctx.rows(fb, -(hist - 1), 1 + F * k).to(ctx.device)
        stage = ctx.stage(fb).to(ctx.device)
        win = seq[:, :hist]
        hist_acts = MD.ctrl_raw_vis(win[:, k:], hide)
        fut = MD.ctrl_raw_vis(seq[:, hist:hist + F * k], False)
        tacts = torch.cat([hist_acts, fut], 1).reshape(len(fb), nb - 1 + F, k, 2, MD.CTRL_DIM)
        _, z_all = model.enc(MD.to_blocks(seq, k), stage)
        zf = model.rollout(z_all[:, :nb], tacts, F)
        for h in hs:
            parts = model.decode(zf[:, h // k - 1])
            target = seq[:, hist + h - 1]
            ya = V.act(target[..., E.I_ACT]).clamp(max=model.n_act - 1)
            for port in (0, 1):
                _action_cols(cols, parts[0][:, port], ya[:, port])
                cols["f"].append(fb.astype(np.int64))
                cols["port"].append(np.full(len(fb), port, np.int8))
                cols["h"].append(np.full(len(fb), h, np.int16))
                cols["event"].append(ctx.event(fb, port, h).astype(np.uint8))
    return _finish(cols)


# ---------------------------------------------------------------- W0SDirect (evaluate.eval_direct, acción)
@register("w0s_direct", version="1", roles=("model",), reducers=("action",),
          lookahead=lambda p: max(p.get("horizons", (6, 7, 12, 13, 18, 19))))
@torch.no_grad()
def w0s_direct(ctx: UnitContext) -> dict:
    """Predictor directo: una pasada con u_{f+1..f+L}; acción en f+h para h ∈ offsets.

    Anti-fuga: solo se leen mandos hasta f+L, con L = max(horizontes pedidos) <= h_max del plan. Si el modelo
    espera ``h_max`` mayor (offsets hasta 32), el resto de la secuencia se rellena con ceros y visibilidad 0.
    La GRU es causal, así que las cabezas h <= L no cambian (prueba ``test_direct_padding_is_causal``).
    """
    model, V, f = ctx.models["model"], ctx.V, ctx.f
    hs = [h for h in ctx.params.get("horizons", (6, 7, 12, 13, 18, 19)) if h in model.offsets]
    if not hs:
        raise ValueError("ningún horizonte pedido está entre los offsets del modelo")
    var = ctx.params.get("variant", "oracle_u")
    regime, hide = _hide(ctx.params)
    L = max(hs)
    cols = defaultdict(list)
    for fb in _chunks(f, ctx.batch):
        win0 = ctx.rows(fb, -(model.hist - 1), 1).to(ctx.device)
        fut = _variant_u(var, ctx.rows(fb, 1, L + 1)[..., E.CTRL0:E.CTRL0 + E.N_CTRL].to(ctx.device), win0)
        u = torch.cat([fut, torch.ones_like(fut[..., :1])], -1)
        if model.h_max > L:
            u = torch.cat([u, torch.zeros(len(fb), model.h_max - L, 2, u.shape[-1], device=u.device)], 1)
        parts = model(DT.apply_regime(win0, regime), u, ctx.stage(fb).to(ctx.device), hide)
        for h in hs:
            j = model.offsets.index(h)
            ya = V.act(ctx.row(fb, h)[..., E.I_ACT].to(ctx.device)).clamp(max=model.heads.n_act - 1)
            for port in (0, 1):
                _action_cols(cols, parts[0][:, j, port], ya[:, port])
                cols["f"].append(fb.astype(np.int64))
                cols["port"].append(np.full(len(fb), port, np.int8))
                cols["h"].append(np.full(len(fb), h, np.int16))
                cols["event"].append(ctx.event(fb, port, h).astype(np.uint8))
    return _finish(cols)


# ---------------------------------------------------------------- tabla mecánica sobre las mismas anclas
@register("table_rc", version="1", roles=(), reducers=("rc", "table_extra"), needs_tables=True,
          lookahead=lambda p: max(p.get("horizons", (7, 13, 19))))
def table_rc(ctx: UnitContext) -> dict:
    """Tabla E0c (ajustada en train, una por puerto; predictability_e1.fit_port) evaluada en las anclas del plan.

    Por (ancla, puerto, h): confianza = best_n/support (-1 si n < 20 o contexto desconocido), acierto de la moda,
    comprometido (confianza >= 0,95 y n >= 20), acierto del back-off E0c y elegibilidad (acción futura en el
    vocabulario de train), con las mismas definiciones que predictability_reliability.score_arrays.
    """
    v, f = ctx.game["view"], ctx.f
    a2i = ctx.tables["action_to_i"]
    cols = defaultdict(list)
    for port in (0, 1):
        for h in ctx.params.get("horizons", (7, 13, 19)):
            ctx.check(f, 0, h + 1)
            table = ctx.tables[(int(h), port)]
            code = P.context_codes(v["action"][f, port], v["action_frame"][f, port], v["airborne"][f, port],
                                   v["hitlag_left"][f, port], v["hitstun_left"][f, port], a2i)
            truth = a2i[np.asarray(v["action"][f + h, port], dtype=np.int64)].astype(np.int64)
            cur = a2i[np.asarray(v["action"][f, port], dtype=np.int64)].astype(np.int64)
            in_table = (code >= 0) & (code < len(table["mode"]))
            valid = np.zeros(len(f), bool)
            valid[in_table] = table["valid"][code[in_table]]
            conf = np.full(len(f), -1.0, np.float64)
            conf[valid] = table["best_n"][code[valid]] / table["support"][code[valid]]
            correct = np.zeros(len(f), bool)
            correct[valid] = table["mode"][code[valid]] == truth[valid]
            pred, committed = P.predict(table, code, cur)
            cols["f"].append(f.astype(np.int64))
            cols["port"].append(np.full(len(f), port, np.int8))
            cols["h"].append(np.full(len(f), h, np.int16))
            cols["conf"].append(conf)
            cols["valid"].append(valid.astype(np.uint8))
            cols["correct"].append(correct.astype(np.uint8))
            cols["committed"].append(committed.astype(np.uint8))
            cols["backoff_correct"].append(((pred == truth) & (truth >= 0)).astype(np.uint8))
            cols["eligible"].append((truth >= 0).astype(np.uint8))
    return _finish(cols)


# ---------------------------------------------------------------- reductores (filas -> registros por partida)
def _groups(rows: dict, keys: tuple):
    """Itera (valores de las claves, filas del grupo) en orden lexicográfico de las claves.

    Ordena una sola vez (orden estable: dentro del grupo se conserva el orden de las unidades) y corta por tramos;
    cada grupo recibe un dict de arrays ya recortados."""
    cols = [np.asarray(rows[k]).astype(np.int64) for k in keys]
    if not len(cols[0]):
        return
    order = np.lexsort(cols[::-1])
    sorted_cols = np.stack([c[order] for c in cols], 1)
    starts = np.flatnonzero(np.r_[True, (sorted_cols[1:] != sorted_cols[:-1]).any(1)])
    ends = np.r_[starts[1:], len(order)]
    for s, e in zip(starts, ends):
        idx = order[s:e]
        yield tuple(int(x) for x in sorted_cols[s]), {k: np.asarray(v)[idx] for k, v in rows.items()}


def mean_record(quantity, h, subset, gi, values: np.ndarray):
    n = int(len(values))
    return dict(kind="mean", quantity=quantity, h=int(h), subset=subset, threshold=None, gi=int(gi), n=n,
                value=float(np.mean(values.astype(np.float64))) if n else None)


@register_reducer("ctrl")
def reduce_ctrl(rows: dict, params: dict) -> list:
    out = []
    for (gi, h), g in _groups(rows, ("gi", "h")):
        allm = np.ones(len(g["h"]), bool)
        for subset, sm in (("all", allm), ("change", g["change"] == 1)):
            for q, col in (("controller_nll", "nll_total"), ("bits_nll", "nll_bits"), ("stick_nll", "nll_stick"),
                           ("cstick_nll", "nll_cstick")):
                out.append(mean_record(q, h, subset, gi, g[col][sm]))
            out.append(mean_record("stick_error", h, subset, gi, 1.0 - g["stick_correct"][sm]))
            out.append(mean_record("cstick_error", h, subset, gi, 1.0 - g["cstick_correct"][sm]))
    return out


@register_reducer("action")
def reduce_action(rows: dict, params: dict) -> list:
    """Error y NLL de acción por partida, en todas las anclas y en eventos. Con ``slot`` (present_q) además por
    papel: ``_opp`` = ranura 1 (rival de la perspectiva), ``_self`` = ranura 0."""
    out = []
    for (gi, h), g in _groups(rows, ("gi", "h")):
        m = np.ones(len(g["h"]), bool)
        ev = g["event"] == 1
        subsets = [("all", m), ("event", ev)]
        if "slot" in g:
            for slot, tag in ((1, "opp"), (0, "self")):
                sm = g["slot"] == slot
                subsets += [(f"all_{tag}", sm), (f"event_{tag}", sm & ev)]
        for subset, sm in subsets:
            out.append(mean_record("action_error", h, subset, gi, 1.0 - g["correct"][sm]))
            out.append(mean_record("action_nll", h, subset, gi, g["nll"][sm]))
    return out


@register_reducer("rc")
def reduce_rc(rows: dict, params: dict) -> list:
    """Riesgo y cobertura por partida y umbral: conteos (acierto, seleccionadas, denominador), como
    predictability_reliability.score_arrays: seleccionada = elegible & conf >= τ (conf < 0 = sin soporte)."""
    taus = tuple(params.get("thresholds", FC.TAU_GRID))
    out = []
    for (gi, h), g in _groups(rows, ("gi", "h")):
        el = g["eligible"] == 1 if "eligible" in g else np.ones(len(g["conf"]), bool)
        conf, cor = g["conf"][el], g["correct"][el] == 1
        den = int(np.count_nonzero(el))
        for tau in taus:
            sel = conf >= tau
            out.append(dict(kind="rc", quantity="risk_coverage", h=int(h), subset="all", threshold=float(tau),
                            gi=int(gi), n=den, correct=int(np.count_nonzero(sel & cor)),
                            selected=int(np.count_nonzero(sel)), denominator=den))
    return out


@register_reducer("table_extra")
def reduce_table_extra(rows: dict, params: dict) -> list:
    """Suelo de (ii-b): error del back-off E0c en la zona de decisión (fuera de K_h) y en la comprometida."""
    out = []
    for (gi, h), g in _groups(rows, ("gi", "h")):
        el, com = g["eligible"] == 1, g["committed"] == 1
        for subset, sm in (("all", el), ("committed", el & com), ("decision", el & ~com)):
            out.append(mean_record("backoff_error", h, subset, gi, 1.0 - g["backoff_correct"][sm]))
    return out


# Registro modular de los bloques que dependen de las cabezas q_route. Se importa al final para que los
# decoradores puedan reutilizar el registro, el contexto y los reductores ya definidos en este módulo.
import focal_metrics_qroute  # noqa: E402,F401
