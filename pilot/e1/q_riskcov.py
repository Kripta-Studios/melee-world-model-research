"""Métricas de q_route que dependen del modelo (ruta_sota/02_MODELO_DEL_RIVAL_Q.md §5-§6; 06 §3.3 AMEND-01).

Funciones PURAS (numpy) sobre registros por ancla, pensadas para que las llame cualquier evaluador (p. ej. el
evaluador focal). No cargan datos ni modelos. Las firmas y las desviaciones están en pilot/e1/Q_ROUTE.md.

Entrada típica: los registros de `evaluate.q_action_records` (o el `q_act_anchors.npz` que escribe train.py), donde
q-act y la tabla mecánica se evalúan sobre EXACTAMENTE las mismas anclas (sha1, puerto, h, f):
    sha1, half ('A'/'B'), port, h, f, true, conf, correct, nll, brier,
    table_valid, table_conf, table_correct, table_committed, backoff_correct, ptab_*, hyb_*.

Guarda anti-test (T11): toda función que recibe identificadores de partida llama a `guard_sha1s`, que recalcula el
split por hash (E.assert_split_allowed) y rechaza cualquier uso tras abrir el test independiente
(E.assert_test_unopened). Solo se admiten partidas de val: V_a/V_b son mitades de val.

Nada de este módulo fija umbrales de puerta: la rejilla τ, el umbral 0,95 de la tabla y el margen 0,005 vienen de
02 §6.2 / 06 §3.3 y se pasan como parámetros con esos valores por defecto.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1common as E  # noqa: E402

TAU_GRID = tuple(round(0.50 + 0.01 * i, 2) for i in range(50)) + (0.995, 0.999)   # 06 §3.3
TABLE_TAU = 0.95
RISK_MARGIN = 0.005
NOISE_FLOOR = 0.005
REPS = 10_000
SEED = 20261121
CHUNK = 256


# ---------------------------------------------------------------- guarda y mitades
def guard_sha1s(sha1s, opening_path=None) -> np.ndarray:
    """Valida identificadores COMPLETOS de partida (sha1 de 40 hex) y devuelve las partidas únicas ordenadas.
    Lanza E.TestSplitAccess si alguna no es de val o si el test independiente ya se abrió."""
    E.assert_test_unopened(opening_path)
    games = np.unique(np.asarray(sha1s).astype(str))
    E.assert_split_allowed([dict(sha1=s, split=E.expected_split(s)) for s in games])
    bad = [s for s in games if E.expected_split(s) != "val"]
    if bad:
        raise E.TestSplitAccess(f"q_riskcov solo opera sobre val: {bad[:3]}")
    return games


def halves(sha1s) -> np.ndarray:
    """'A' (V_a) / 'B' (V_b) por ancla (02 §6.0)."""
    cache = {s: E.val_half(s) for s in np.unique(np.asarray(sha1s).astype(str))}
    return np.array([cache[s] for s in np.asarray(sha1s).astype(str)])


def select(rec: dict, mask) -> dict:
    """Subconjunto de un registro por ancla (dict de arrays de la misma longitud)."""
    mask = np.asarray(mask, bool)
    return {k: np.asarray(v)[mask] for k, v in rec.items()}


def concat(records) -> dict:
    keys = list(records[0])
    return {k: np.concatenate([np.asarray(r[k]) for r in records]) for k in keys}


# ---------------------------------------------------------------- conteos por partida
def _game_index(sha1s, opening_path=None):
    games = guard_sha1s(sha1s, opening_path)
    return games, np.searchsorted(games, np.asarray(sha1s).astype(str))


def selective_counts(sha1s, conf, correct, taus=TAU_GRID, eligible=None, opening_path=None):
    """Conteos suficientes de riesgo-cobertura por partida: (partidas, counts [G, T, 3]) con columnas
    (aciertos seleccionados, seleccionados, denominador). Seleccionado = elegible, conf finita y conf >= τ.
    Mismo formato que `predictability_reliability.bootstrap_cells`."""
    conf = np.asarray(conf, np.float64)
    correct = np.asarray(correct, bool)
    elig = np.ones(len(conf), bool) if eligible is None else np.asarray(eligible, bool)
    games, gi = _game_index(sha1s, opening_path)
    out = np.zeros((len(games), len(taus), 3), np.int64)
    fin = np.isfinite(conf)
    for j, t in enumerate(taus):
        sel = elig & fin & (conf >= t)
        out[:, j, 0] = np.bincount(gi, sel & correct, len(games))
        out[:, j, 1] = np.bincount(gi, sel, len(games))
        out[:, j, 2] = np.bincount(gi, elig, len(games))
    return games, out


def _ratio(a, b):
    return float(a / b) if b else None


def _cov_risk(counts, weighting):
    """counts [G, 3] -> (cobertura, riesgo). pooled: cocientes de sumas (ponderación por ancla). game: media de
    cocientes por partida con igual peso; para el riesgo se excluyen las partidas sin seleccionados."""
    if weighting == "pooled":
        s = counts.sum(0)
        acc = _ratio(s[0], s[1])
        return _ratio(s[1], s[2]), (None if acc is None else 1.0 - acc)
    if weighting != "game":
        raise ValueError(weighting)
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = counts[:, 1] / counts[:, 2]
        risk = 1.0 - counts[:, 0] / counts[:, 1]
    cov, risk = cov[np.isfinite(cov)], risk[np.isfinite(risk)]
    return (float(cov.mean()) if len(cov) else None), (float(risk.mean()) if len(risk) else None)


def risk_coverage(sha1s, conf, correct, taus=TAU_GRID, eligible=None, weighting="game", opening_path=None):
    """Curva puntual en la rejilla: lista de dicts {tau, coverage, risk, n_selected, n} (None si la celda está vacía)."""
    _, cnt = selective_counts(sha1s, conf, correct, taus, eligible, opening_path)
    out = []
    for j, t in enumerate(taus):
        cov, risk = _cov_risk(cnt[:, j], weighting)
        out.append(dict(tau=float(t), coverage=cov, risk=risk, n_selected=int(cnt[:, j, 1].sum()),
                        n=int(cnt[:, j, 2].sum())))
    return out


def calibrate_tau(sha1s, conf, correct, ref_risk, taus=TAU_GRID, eligible=None, weighting="game",
                  opening_path=None):
    """Paso 2 de 02 §6.2: el MENOR τ de la rejilla con riesgo_modelo <= ref_risk. Celdas sin seleccionados no son
    candidatas. Devuelve None si ningún τ lo cumple (el modelo no iguala el riesgo de la tabla en V_a)."""
    if ref_risk is None:
        return None
    for row in risk_coverage(sha1s, conf, correct, sorted(taus), eligible, weighting, opening_path):
        if row["risk"] is not None and row["risk"] <= ref_risk:
            return row["tau"]
    return None


# ---------------------------------------------------------------- bootstrap por partida
def _ci(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return [float(v) for v in np.percentile(x, [2.5, 97.5])] if len(x) else None


def _boot_idx(n_games, reps, seed):
    rng = np.random.default_rng(seed)
    for first in range(0, reps, CHUNK):
        yield rng.integers(0, n_games, size=(min(CHUNK, reps - first), n_games))


def _cov_risk_batch(z, weighting):
    """z [b, G, 3] (partidas remuestreadas) -> (cov [b], risk [b])."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if weighting == "pooled":
            s = z.sum(1)
            return s[:, 1] / s[:, 2], 1.0 - s[:, 0] / s[:, 1]
        cov = z[:, :, 1] / z[:, :, 2]
        risk = 1.0 - z[:, :, 0] / z[:, :, 1]
        return np.nanmean(cov, 1), np.nanmean(risk, 1)


def paired_delta(sha1s, sel_model, cor_model, sel_ref, cor_ref, eligible=None, weighting="game", reps=REPS,
                 seed=SEED, opening_path=None) -> dict:
    """Δcov = cov_modelo − cov_ref y Δrisk = riesgo_modelo − riesgo_ref sobre LAS MISMAS anclas, con IC95 percentil
    por partida y remuestreo emparejado (las mismas partidas para los dos sujetos). sel_* y cor_* son booleanos por
    ancla (seleccionado y acertado)."""
    elig = np.ones(len(sel_model), bool) if eligible is None else np.asarray(eligible, bool)
    games, gi = _game_index(sha1s, opening_path)
    G = len(games)

    def counts(sel, cor):
        sel = np.asarray(sel, bool) & elig
        return np.stack([np.bincount(gi, sel & np.asarray(cor, bool), G), np.bincount(gi, sel, G),
                         np.bincount(gi, elig, G)], 1).astype(np.int64)

    cm, cr = counts(sel_model, cor_model), counts(sel_ref, cor_ref)
    cov_m, risk_m = _cov_risk(cm, weighting)
    cov_r, risk_r = _cov_risk(cr, weighting)
    dcov, drisk = [], []
    for idx in _boot_idx(G, reps, seed):
        a_cov, a_risk = _cov_risk_batch(cm[idx], weighting)
        b_cov, b_risk = _cov_risk_batch(cr[idx], weighting)
        dcov.append(a_cov - b_cov)
        drisk.append(a_risk - b_risk)
    sub = lambda a, b: None if a is None or b is None else a - b  # noqa: E731
    return dict(point=dict(coverage_model=cov_m, coverage_ref=cov_r, risk_model=risk_m, risk_ref=risk_r,
                           delta_coverage=sub(cov_m, cov_r), delta_risk=sub(risk_m, risk_r)),
                ci95=dict(delta_coverage=_ci(np.concatenate(dcov)), delta_risk=_ci(np.concatenate(drisk))),
                n_games=G, n_anchors=int(elig.sum()), weighting=weighting, reps=reps, seed=seed,
                bootstrap_unit="game")


# ---------------------------------------------------------------- protocolo (ii-a), 02 §6.2 / 06 §3.3
def gate_ii_a(rec: dict, h: int, port_mask=None, taus=TAU_GRID, table_tau=TABLE_TAU, weighting="game",
              sigma_seeds=None, margin=RISK_MARGIN, noise_floor=NOISE_FLOOR, exclude_games_b=(), reps=REPS,
              seed=SEED, eligible=None, opening_path=None) -> dict:
    """Cobertura selectiva de q-act frente a la tabla mecánica, con calibración en V_a y estimando en V_b.

    rec: registros por ancla con table_* (mismas anclas para modelo y tabla). Pasos: (2) r*_h = riesgo de la tabla a
    `table_tau` en V_a; τ_h = menor τ con riesgo_q-act(V_a) <= r*_h. (3) En V_b: Δcov_h y Δrisk_h con IC por partida.
    (4) Criterios de 06 §3.3 como booleanos (no se decide nada aquí). (5) `exclude_games_b`: sensibilidad sin las
    partidas exploratorias. Selección de la tabla: válida (n >= 20) y conf >= table_tau; a 0,95 equivale a
    'comprometido'. La clase OTHER se conserva: una verdad OTHER es un fallo para la tabla."""
    m = np.asarray(rec["h"]) == h
    if port_mask is not None:
        m &= np.asarray(port_mask, bool)
    if eligible is not None:
        m &= np.asarray(eligible, bool)
    r = select(rec, m)
    guard_sha1s(r["sha1"], opening_path)
    half = halves(r["sha1"])
    tconf = np.where(np.asarray(r["table_valid"], bool), np.asarray(r["table_conf"], np.float64), np.nan)
    A, B = half == "A", half == "B"
    if len(exclude_games_b):
        B &= ~np.isin(np.asarray(r["sha1"]).astype(str), np.asarray(exclude_games_b).astype(str))
    out = dict(h=int(h), n_anchors_A=int(A.sum()), n_anchors_B=int(B.sum()), weighting=weighting,
               table_tau=table_tau, excluded_games_b=len(exclude_games_b))
    if not A.any() or not B.any():
        out.update(status="sin_anclas_en_V_a_o_V_b")
        return out
    ref_A = risk_coverage(r["sha1"][A], tconf[A], r["table_correct"][A], (table_tau,), None, weighting,
                          opening_path)[0]
    tau = calibrate_tau(r["sha1"][A], r["conf"][A], r["correct"][A], ref_A["risk"], taus, None, weighting,
                        opening_path)
    out.update(table_V_a=ref_A, r_star=ref_A["risk"], tau=tau)
    if tau is None:
        out.update(status="tau_no_alcanzable_en_V_a")
        return out
    fin = np.isfinite(tconf)
    d = paired_delta(r["sha1"][B], np.asarray(r["conf"])[B] >= tau, r["correct"][B],
                     fin[B] & (np.nan_to_num(tconf[B], nan=-1.0) >= table_tau), r["table_correct"][B],
                     None, weighting, reps, seed, opening_path)
    out.update(V_b=d, status="ok")
    dc, ci_c, ci_r = d["point"]["delta_coverage"], d["ci95"]["delta_coverage"], d["ci95"]["delta_risk"]
    noise = 2 * max(sigma_seeds if sigma_seeds is not None else 0.0, noise_floor)
    out["criteria"] = dict(
        delta_cov_positive=None if dc is None else dc > 0,
        ci_excludes_zero=None if ci_c is None else ci_c[0] > 0,
        above_noise=None if dc is None else abs(dc) > noise,
        risk_upper_within_margin=None if ci_r is None else ci_r[1] <= margin,
        noise_threshold=noise, sigma_seeds=sigma_seeds, margin=margin,
        note="sigma_seeds=None usa solo el suelo 0,005; con cinco semillas pásese σ (ddof=1)")
    return out


def ii_b(sha1s, model_correct, baselines: dict, decision_mask, reps=REPS, seed=SEED, opening_path=None) -> dict:
    """(ii-b) de 06 §3.3: en la zona de decisión (anclas fuera de la cobertura de la tabla), reducción relativa del
    error de q-act frente al MEJOR de las líneas base, elegido sobre el mismo conjunto (lo más exigente para q).
    baselines: {nombre: acierto por ancla}. Devuelve el error de cada uno, la base elegida, la reducción relativa
    (err_base − err_q)/err_base y su IC95 por partida (emparejado)."""
    dm = np.asarray(decision_mask, bool)
    s = np.asarray(sha1s).astype(str)[dm]
    games, gi = _game_index(s, opening_path)
    G = len(games)
    err = lambda c: np.bincount(gi, ~np.asarray(c, bool)[dm], G)  # noqa: E731
    n = np.bincount(gi, None, G)
    e_q = err(model_correct)
    e_b = {k: err(v) for k, v in baselines.items()}
    rate = {k: float(v.sum() / n.sum()) for k, v in e_b.items()}
    best = min(rate, key=rate.get)
    rq = float(e_q.sum() / n.sum())
    draws = []
    for idx in _boot_idx(G, reps, seed):
        with np.errstate(divide="ignore", invalid="ignore"):
            q_ = e_q[idx].sum(1) / n[idx].sum(1)
            b_ = e_b[best][idx].sum(1) / n[idx].sum(1)
            draws.append((b_ - q_) / b_)
    return dict(error_model=rq, error_baselines=rate, best_baseline=best,
                relative_reduction=(rate[best] - rq) / rate[best] if rate[best] else None,
                ci95=_ci(np.concatenate(draws)), n_anchors=int(n.sum()), n_games=G, reps=reps, seed=seed,
                weighting="pooled")


# ---------------------------------------------------------------- curva completa y AURC (M4)
def risk_coverage_curve(conf, correct):
    """Curva completa: anclas por confianza descendente (empates por orden estable) -> (cobertura, riesgo)."""
    conf = np.asarray(conf, np.float64)
    order = np.argsort(-conf, kind="stable")
    err = (~np.asarray(correct, bool)[order]).astype(np.float64)
    k = np.arange(1, len(err) + 1)
    return k / len(err), np.cumsum(err) / k


def aurc(conf, correct) -> float | None:
    """Área bajo la curva riesgo-cobertura (media del riesgo en cada cobertura k/n)."""
    if not len(conf):
        return None
    return float(risk_coverage_curve(conf, correct)[1].mean())


def aurc_bootstrap(sha1s, conf, correct, reps=REPS, seed=SEED, opening_path=None) -> dict:
    """AURC puntual e IC95 por partida (remuestreo de partidas completas)."""
    games, gi = _game_index(sha1s, opening_path)
    conf, correct = np.asarray(conf, np.float64), np.asarray(correct, bool)
    # Orden global una sola vez; una réplica repite cada ancla tantas veces como su partida salga en el remuestreo
    # (las copias quedan contiguas: empates resueltos por el orden estable original).
    order = np.argsort(-conf, kind="stable")
    err_sorted = (~correct[order]).astype(np.float64)
    g_sorted = gi[order]
    draws = []
    for idx in _boot_idx(len(games), reps, seed):
        for row in idx:
            w = np.bincount(row, None, len(games)).astype(np.int64)[g_sorted]
            e = np.repeat(err_sorted, w)
            draws.append(float((np.cumsum(e) / np.arange(1, len(e) + 1)).mean()) if len(e) else np.nan)
    return dict(aurc=aurc(conf, correct), ci95=_ci(np.array(draws, np.float64)), reps=reps, seed=seed,
                n_games=len(games))


# ---------------------------------------------------------------- calibración (M5) y Brier (M6)
def _bins(conf, n_bins):
    return np.minimum((np.asarray(conf, np.float64) * n_bins).astype(np.int64), n_bins - 1)


def ece(conf, correct, n_bins=10) -> float | None:
    """ECE con bins de igual anchura sobre la confianza máxima (como `bootstrap_deciles`), ponderado por ancla."""
    conf = np.asarray(conf, np.float64)
    if not len(conf):
        return None
    b = _bins(conf, n_bins)
    n = np.bincount(b, None, n_bins)
    acc = np.bincount(b, np.asarray(correct, np.float64), n_bins)
    cs = np.bincount(b, conf, n_bins)
    return float(np.abs(acc - cs).sum() / n.sum())


def ece_bootstrap(sha1s, conf, correct, n_bins=10, reps=REPS, seed=SEED, opening_path=None) -> dict:
    """ECE puntual, IC95 percentil por partida y ECE corregido por sesgo 2·ECE − media(ECE*) (02 §6.1). El IC
    percentil NO es un intervalo del puntual (el ECE remuestreado tiene sesgo positivo)."""
    games, gi = _game_index(sha1s, opening_path)
    G = len(games)
    conf = np.asarray(conf, np.float64)
    b = _bins(conf, n_bins)
    cell = gi * n_bins + b
    x = np.stack([np.bincount(cell, np.asarray(correct, np.float64), G * n_bins),
                  np.bincount(cell, None, G * n_bins),
                  np.bincount(cell, conf, G * n_bins)], -1).reshape(G, n_bins, 3)
    tot = x.sum(0)
    point = float(np.abs(tot[:, 0] - tot[:, 2]).sum() / tot[:, 1].sum()) if tot[:, 1].sum() else None
    draws = []
    for idx in _boot_idx(G, reps, seed):
        z = x[idx].sum(1)
        draws.append(np.abs(z[:, :, 0] - z[:, :, 2]).sum(1) / z[:, :, 1].sum(1))
    draws = np.concatenate(draws)
    mean_b = float(np.nanmean(draws))
    return dict(ece=point, ci95=_ci(draws), ece_bias_corrected=None if point is None else 2 * point - mean_b,
                mean_bootstrap=mean_b, n_bins=n_bins, reps=reps, seed=seed, n_games=G)


def ece_binary(p1, y, n_bins=10) -> float | None:
    """Calibración de una Bernoulli (cada bit de q-ctrl, M5): bins de igual anchura sobre P(y=1); |frecuencia −
    probabilidad media| ponderado por ancla."""
    p1 = np.asarray(p1, np.float64)
    if not len(p1):
        return None
    b = _bins(p1, n_bins)
    n = np.bincount(b, None, n_bins)
    return float(np.abs(np.bincount(b, np.asarray(y, np.float64), n_bins) - np.bincount(b, p1, n_bins)).sum()
                 / n.sum())


def brier(probs, y) -> np.ndarray:
    """Brier multiclase por ancla: Σ_a (p(a) − 1[a = y])² (M6)."""
    P = np.asarray(probs, np.float64)
    oh = np.zeros_like(P)
    oh[np.arange(len(P)), np.asarray(y)] = 1
    return ((P - oh) ** 2).sum(1)


def nll(probs, y, eps=1e-12) -> np.ndarray:
    P = np.asarray(probs, np.float64)
    return -np.log(np.clip(P[np.arange(len(P)), np.asarray(y)], eps, 1))


# ---------------------------------------------------------------- híbrido tabla + red (02 §5)
def hybrid_gate(p_table, committed, p_net) -> np.ndarray:
    """H-GATE: p_H = p_T(·|c) en anclas comprometidas (c ∈ K_h) y p_net en el resto. p_net puede ser q-act o la
    mezcla del predictor directo con q-seq; las dos matrices deben compartir clases (vocabulario train + OTHER)."""
    pt, pn = np.asarray(p_table, np.float64), np.asarray(p_net, np.float64)
    if pt.shape != pn.shape:
        raise ValueError(f"clases distintas: {pt.shape} != {pn.shape}")
    return np.where(np.asarray(committed, bool)[:, None], pt, pn)


def zone_summary(rec: dict, prefix="", h=None, port_mask=None) -> dict:
    """M3 puntual por zona (all/committed/decision) para un sujeto de los registros: prefix '' (q-act), 'ptab_',
    'hyb_' o 'table_'/'backoff_' (solo acierto). Devuelve acierto, NLL y Brier medios por zona (None si vacía)."""
    m = np.ones(len(rec["f"]), bool)
    if h is not None:
        m &= np.asarray(rec["h"]) == h
    if port_mask is not None:
        m &= np.asarray(port_mask, bool)
    zones = dict(all=m)
    if "table_committed" in rec:
        c = np.asarray(rec["table_committed"], bool)
        zones.update(committed=m & c, decision=m & ~c)
    out = {}
    for z, zm in zones.items():
        row = dict(n=int(zm.sum()))
        for key in ("correct", "nll", "brier"):
            k = prefix + key
            if k in rec and zm.any():
                row[key if key != "correct" else "accuracy"] = float(np.asarray(rec[k], np.float64)[zm].mean())
        out[z] = row
    return out
