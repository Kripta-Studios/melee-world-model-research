"""T-07 · Análisis preregistrado de las etapas de juego A0, A1 y E3 (ruta_sota/05_PREREGISTRO_E3_BORRADOR.md §3, §7-§11).

Todos los umbrales y diseños se leen de `prereg_config.json` (el preregistro en forma de datos); este módulo no tiene
constantes de decisión propias. Entrada: filas JSONL de «una fila por partida» (04 §8), validadas con `schema.py`.

Estimador (05 §9-§10, EXPERIMENT_PLAN §7):
- métrica primaria `stock_margin`, coprimaria `score`; macropromedio con igual peso por estrato (rival × escenario);
- contraste Δ = macro(tratamiento) − macro(control) sobre los estratos comunes;
- bootstrap jerárquico por bloques `pair_id` (el par con cambio de puerto), estratificado por (rival × escenario) e
  independiente por brazo (EST-P: solo nivel de bloques; ρ_x = 0 como en R5). Con pocos bloques por estrato
  (4 en una celda de 48) el bootstrap ingenuo infraestima la varianza en (m−1)/m; se usa el bootstrap de
  reescalado de Rao-Wu (m−1 extracciones con peso m/(m−1)), que la hace insesgada. Decisión de implementación;
- p unilateral = (1 + #{Δ* ≤ 0}) / (B + 1); bilateral = min(1, 2·min de las dos colas); IC por percentiles;
- EST-R (HP-2): unidad = checkpoint (`ckpt_id`), t con df = 2S − 2 sobre medias por checkpoint y bootstrap
  jerárquico (checkpoints y luego bloques dentro de cada uno);
- Holm sobre cada familia; los Fisher de victoria (A1) usan victorias = `score == 1`.

Uso (CLI):
  python -X utf8 pilot/e3/analysis.py --rows filas.jsonl --stage A0 [--out res.json]
  python -X utf8 pilot/e3/analysis.py --rows filas.jsonl --stage A1 --n-per-cell 48
  python -X utf8 pilot/e3/analysis.py --rows filas.jsonl --stage E3_cribado
  python -X utf8 pilot/e3/analysis.py --rows filas.jsonl --stage E3_confirmacion --confirmed-D 12,6
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import schema as S  # noqa: E402

DEFAULT_CONFIG = os.path.join(HERE, "prereg_config.json")


def load_config(path: str = DEFAULT_CONFIG) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------- selección y métricas
def select(rows, **crit) -> list:
    """Filas cuyo campo es igual al valor (o pertenece a la lista/tupla dada)."""
    out = []
    for r in rows:
        if all((r.get(k) in v) if isinstance(v, (list, tuple, set)) else (r.get(k) == v) for k, v in crit.items()):
            out.append(r)
    return out


def ok_rows(rows) -> list:
    return [r for r in rows if r["status"] == "ok"]


def metric_value(r, metric: str) -> float:
    if metric == "win":
        return float(r["score"] == 1)
    return float(r[metric])


def fail_rate(rows) -> float:
    return sum(r["status"] != "ok" for r in rows) / len(rows) if rows else float("nan")


# ---------------------------------------------------------------- bootstrap por bloques
class Group:
    """Filas válidas de un brazo -> por estrato, bloques pair_id con (suma de la métrica, nº de partidas)."""

    def __init__(self, rows, metric: str, strata_keys, block_key="pair_id", block_scope=("cell_id",)):
        d = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
        for r in ok_rows(rows):
            s = tuple(r[k] for k in strata_keys)
            b = tuple(r[k] for k in block_scope) + (r[block_key],)
            acc = d[s][b]
            acc[0] += metric_value(r, metric)
            acc[1] += 1
        self.strata = {s: (np.array([v[0] for v in bl.values()]), np.array([v[1] for v in bl.values()], float))
                       for s, bl in d.items()}
        self.n = int(sum(c.sum() for _, c in self.strata.values()))

    def means(self) -> dict:
        return {s: float(su.sum() / c.sum()) for s, (su, c) in self.strata.items()}

    def replicates(self, B: int, rng, scheme: str = "rao_wu_m_minus_1") -> dict:
        """Por estrato, B medias bootstrap (Rao-Wu: m−1 bloques con reemplazo, peso m/(m−1))."""
        out = {}
        for s in sorted(self.strata):
            su, c = self.strata[s]
            m = len(su)
            if m == 1:
                out[s] = np.full(B, su[0] / c[0])
                continue
            if scheme == "rao_wu_m_minus_1":
                W = rng.multinomial(m - 1, np.full(m, 1.0 / m), size=B) * (m / (m - 1))
            elif scheme == "naive":
                W = rng.multinomial(m, np.full(m, 1.0 / m), size=B).astype(float)
            else:
                raise ValueError(scheme)
            out[s] = (W @ su) / (W @ c)
        return out


def _pvals(reps: np.ndarray) -> tuple:
    B = len(reps)
    pg = (1 + int((reps <= 0).sum())) / (B + 1)
    pl = (1 + int((reps >= 0).sum())) / (B + 1)
    return pg, pl, min(1.0, 2 * min(pg, pl))


def contrast(treat_rows, ctrl_rows, metric: str, cfg: dict, rng, B: int | None = None, memo: dict | None = None,
             keys: tuple = ("T", "C")) -> dict:
    """Δ macro (tratamiento − control) con IC y p por bootstrap estratificado de bloques pair_id."""
    bcfg = cfg["bootstrap"]
    B = B or bcfg["replicas"]
    strata_keys = cfg["metrics"]["macro_strata"]
    memo = {} if memo is None else memo

    def reps_of(rows, key):
        mk = (key, metric)
        if mk not in memo:
            g = Group(rows, metric, strata_keys)
            memo[mk] = (g, g.replicates(B, rng, bcfg["scheme"]))
        return memo[mk]

    gT, rT = reps_of(treat_rows, keys[0])
    gC, rC = reps_of(ctrl_rows, keys[1])
    common = sorted(set(gT.strata) & set(gC.strata))
    res = dict(metric=metric, n_treat=gT.n, n_ctrl=gC.n, strata=len(common),
               strata_missing=sorted(map(list, set(gT.strata) ^ set(gC.strata))),
               one_block_strata=sum(len(gT.strata[s][0]) == 1 or len(gC.strata[s][0]) == 1 for s in common))
    if not common:
        return {**res, "delta": None, "p_greater": None, "p_less": None, "p_two": None, "ci": None, "se": None}
    mT, mC = gT.means(), gC.means()
    delta = float(np.mean([mT[s] - mC[s] for s in common]))
    reps = np.mean([rT[s] - rC[s] for s in common], axis=0)
    pg, pl, p2 = _pvals(reps)
    alpha = 1 - bcfg["ci_level"]
    ci = [float(np.quantile(reps, alpha / 2)), float(np.quantile(reps, 1 - alpha / 2))]
    return {**res, "delta": delta, "p_greater": pg, "p_less": pl, "p_two": p2, "ci": ci, "se": float(reps.std(ddof=1))}


def fisher_greater(treat_rows, ctrl_rows) -> dict:
    """Fisher exacto unilateral (victorias del tratamiento > control), victorias = score == 1."""
    t, c = ok_rows(treat_rows), ok_rows(ctrl_rows)
    x1, n1 = sum(r["score"] == 1 for r in t), len(t)
    x0, n0 = sum(r["score"] == 1 for r in c), len(c)
    if not n1 or not n0:
        return dict(x1=x1, n1=n1, x0=x0, n0=n0, p=None)
    p = float(stats.fisher_exact([[x1, n1 - x1], [x0, n0 - x0]], alternative="greater")[1])
    return dict(x1=x1, n1=n1, x0=x0, n0=n0, p=p)


def holm(pvals, alpha: float) -> dict:
    """Holm por pasos descendentes. p = None (contraste no evaluable) cuenta como 1 y nunca se rechaza."""
    p = np.array([1.0 if v is None else float(v) for v in pvals])
    m = len(p)
    order = np.argsort(p, kind="stable")
    reject = np.zeros(m, bool)
    adj = np.zeros(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[i]))
        adj[i] = running
    for k, i in enumerate(order):
        if p[i] <= alpha / (m - k) and pvals[i] is not None:
            reject[i] = True
        else:
            break
    return dict(reject=reject.tolist(), p_adj=adj.tolist(), m=m, alpha=alpha)


# ---------------------------------------------------------------- descriptivos y sensibilidad
def iqm(x) -> float:
    x = np.asarray(x, float)
    return float(stats.trim_mean(x, 0.25)) if len(x) else float("nan")


def prob_superiority(x, y) -> float:
    """P(X > Y) + 0,5 P(X = Y) sobre todos los pares de partidas (estilo rliable)."""
    x, y = np.sort(np.asarray(x, float)), np.sort(np.asarray(y, float))
    if not len(x) or not len(y):
        return float("nan")
    lt = np.searchsorted(y, x, side="left")
    le = np.searchsorted(y, x, side="right")
    return float((lt.sum() + 0.5 * (le - lt).sum()) / (len(x) * len(y)))


def cell_table(rows) -> list:
    """Tabla por (fase, brazo, D, rival): partidas, fallos, victorias, empates y margen."""
    d = defaultdict(list)
    for r in rows:
        d[(r["phase"], r["arm"], r["delay_D"], r["b_spec"])].append(r)
    out = []
    for (ph, arm, D, riv), rs in sorted(d.items(), key=lambda kv: tuple(map(str, kv[0]))):
        ok = ok_rows(rs)
        m = np.array([r["stock_margin"] for r in ok], float)
        out.append(dict(phase=ph, arm=arm, delay_D=D, rival=riv, n=len(rs), n_ok=len(ok),
                        fail_rate=fail_rate(rs), wins=sum(r["score"] == 1 for r in ok),
                        draws=sum(r["score"] == 0.5 for r in ok), timeouts=sum(bool(r["timeout"]) for r in ok),
                        margin_mean=float(m.mean()) if len(m) else None,
                        margin_sd=float(m.std(ddof=1)) if len(m) > 1 else None, margin_iqm=iqm(m)))
    return out


def noise_estimates(rows, strata=("cell_id", "stage")) -> dict:
    """σ̂ del margen (residuos frente a la media de celda × escenario) y ρ̂_b dentro del par pair_id."""
    ok = ok_rows(rows)
    groups = defaultdict(list)
    for r in ok:
        groups[tuple(r[k] for k in strata)].append(r)
    res, dof = {}, 0
    for g, rs in groups.items():
        mu = np.mean([r["stock_margin"] for r in rs])
        for r in rs:
            res[(r["cell_id"], r["game_index"])] = r["stock_margin"] - mu
        dof += len(rs) - 1
    if dof <= 0:
        return dict(sigma=None, rho_b=None, n=len(ok), pairs=0)
    sigma2 = sum(v * v for v in res.values()) / dof
    pairs = defaultdict(list)
    for r in ok:
        pairs[(r["cell_id"], r["pair_id"])].append(res[(r["cell_id"], r["game_index"])])
    prods = [v[0] * v[1] for v in pairs.values() if len(v) == 2]
    rho = float(np.mean(prods) / sigma2) if prods and sigma2 > 0 else None
    return dict(sigma=float(math.sqrt(sigma2)), rho_b=rho, n=len(ok), pairs=len(prods))


def operational(rows, cfg) -> dict:
    """Brazos con más del umbral operativo de fallos (status != ok) -> inválidos (05 §9, §11)."""
    lim = cfg["operational"]["max_fail_rate_per_arm"]
    by = defaultdict(list)
    for r in rows:
        by[(r["phase"], r["arm"])].append(r)
    out = {f"{ph}|{arm}": dict(n=len(rs), fail_rate=fail_rate(rs), invalid=fail_rate(rs) > lim)
           for (ph, arm), rs in sorted(by.items())}
    return out


def _arm_invalid(op, phase, arm) -> bool:
    return op.get(f"{phase}|{arm}", {}).get("invalid", False)


# ---------------------------------------------------------------- A0
def analyze_A0(rows, cfg, B=None, seed=None) -> dict:
    c = cfg["A0"]
    rng = np.random.default_rng(cfg["bootstrap"]["seed"] if seed is None else seed)
    a0 = select(rows, phase=c["phase"])
    out = dict(stage="A0", table=cell_table(a0), operational=operational(a0, cfg), noise=noise_estimates(a0))
    # criterio 24/48 -> 200 por celda
    k = c["criterion_200"]
    cell = ok_rows(select(a0, arm=k["arm"], delay_D=k["delay_D"], b_spec=k["rival"]))
    wins = sum(r["score"] == 1 for r in cell)
    if len(cell) != k["n_games"]:
        crit = dict(status="no_evaluable", reason=f"la celda tiene {len(cell)} partidas válidas, no {k['n_games']}",
                    wins=wins, n=len(cell), n_per_cell=None)
    else:
        met = wins >= k["min_wins"]
        crit = dict(status="cumple" if met else "no_cumple", wins=wins, n=len(cell),
                    n_per_cell=k["n_per_cell_if_met"] if met else k["n_per_cell_otherwise"], applies_to=k["applies_to"])
    out["criterion_200"] = crit
    # S-1: d − a′ > 0 (p < α₁) en alguna D >= 4
    s1 = c["S1"]
    d_rows = select(a0, b_spec=s1["rivals"], **s1["treatment"])
    memo, res = {}, []
    for D in s1["delays"]:
        ctl = select(a0, arm=s1["control_arm"], delay_D=D, b_spec=s1["rivals"])
        ct = contrast(d_rows, ctl, cfg["metrics"]["primary"], cfg, rng, B, memo, keys=("d", f"a_own|{D}"))
        ct["delay_D"] = D
        ct["positive"] = bool(ct["delta"] is not None and ct["delta"] > 0 and ct["p_greater"] < s1["alpha_one_sided"])
        res.append(ct)
    out["S1"] = dict(contrasts=res, stop=not any(r["positive"] for r in res),
                     note="S-1 dispara (stop = true) si ninguna D >= 4 da d − a′ > 0 con p < α₁")
    # puertas del arnés
    gates = []
    for gt in c["harness_gates"]:
        rs = ok_rows(select(rows, **gt["select"]))
        w = sum(r["score"] == 1 for r in rs)
        lo, hi = gt["wins_range"]
        st = "incompleta" if len(rs) != gt["n_games"] else ("pasa" if lo <= w <= hi else "falla")
        gates.append(dict(name=gt["name"], n=len(rs), wins=w, range=[lo, hi], status=st))
    out["harness_gates"] = gates
    return out


# ---------------------------------------------------------------- A1
def analyze_A1(rows, cfg, n_per_cell=None, B=None, seed=None) -> dict:
    c = cfg["A1"]
    rng = np.random.default_rng(cfg["bootstrap"]["seed"] if seed is None else seed)
    a1 = select(rows, phase=c["phase"])
    op = operational(a1, cfg)
    fam = c["family_rivals"]
    memo, names, margin, victory, cells_n = {}, [], [], [], []
    for arm in c["treatment_arms"]:
        for D in c["delays"]:
            T = select(a1, arm=arm, delay_D=D, b_spec=fam)
            Ct = select(a1, arm=c["control_arm"], delay_D=D, b_spec=fam)
            ct = contrast(T, Ct, cfg["metrics"]["primary"], cfg, rng, B, memo, keys=(f"{arm}|{D}", f"ctl|{D}"))
            invalid = _arm_invalid(op, c["phase"], arm) or _arm_invalid(op, c["phase"], c["control_arm"])
            ct["arm"], ct["delay_D"], ct["invalid_arm"] = arm, D, invalid
            fz = fisher_greater(T, Ct)
            p_m = None if invalid or ct["delta"] is None or ct["strata_missing"] else ct["p_greater"]
            p_w = None if invalid else fz["p"]
            names.append(f"{arm}|D={D}")
            margin.append((ct, p_m))
            victory.append((fz, p_w))
            for riv in fam:
                for who in (arm, c["control_arm"]):
                    cells_n.append(len(ok_rows(select(a1, arm=who, delay_D=D, b_spec=riv))))
    hm = holm([p for _, p in margin], c["holm_alpha"])
    hv = holm([p for _, p in victory], c["holm_alpha"])
    any_rej = any(hm["reject"]) or any(hv["reject"])
    min_n = min(cells_n) if cells_n else 0
    gate = A1_harness_gate(rows, cfg, rng, B)
    if gate["status"] != "pasa":
        verdict = "no_interpretable"
    elif any_rej:
        verdict = "pasa"
    elif min_n >= c["kill_requires_n_per_cell"] and not any(m[0]["invalid_arm"] for m in margin):
        verdict = "muerte"
    else:
        verdict = "inconcluso"
    desc = []
    for arm in c["treatment_arms"]:
        for D in c["delays"]:
            T = select(a1, arm=arm, delay_D=D, b_spec=c["descriptive_rivals"])
            Ct = select(a1, arm=c["control_arm"], delay_D=D, b_spec=c["descriptive_rivals"])
            if T and Ct:
                dct = contrast(T, Ct, cfg["metrics"]["primary"], cfg, rng, B, None)
                desc.append(dict(arm=arm, delay_D=D, delta=dct["delta"], ci=dct["ci"]))
    return dict(stage="A1", contrasts=[dict(name=n, margin=m[0], p_margin=m[1], victory=v[0], p_victory=v[1],
                                            reject_margin=rm, reject_victory=rv,
                                            p_sup=prob_superiority([r["stock_margin"] for r in ok_rows(select(
                                                a1, arm=m[0]["arm"], delay_D=m[0]["delay_D"], b_spec=fam))],
                                                [r["stock_margin"] for r in ok_rows(select(
                                                    a1, arm=c["control_arm"], delay_D=m[0]["delay_D"], b_spec=fam))]))
                                       for n, m, v, rm, rv in zip(names, margin, victory, hm["reject"], hv["reject"])],
                holm_margin=hm, holm_victory=hv, min_valid_games_per_cell=min_n, n_per_cell_declared=n_per_cell,
                harness_gate=gate, verdict=verdict, descriptive=desc, operational=op, table=cell_table(a1),
                note=("con 48 por celda y sin rechazo el veredicto es «inconcluso»; la muerte exige "
                      f"{c['kill_requires_n_per_cell']} partidas válidas por celda (05 §3.2)"))


def A1_harness_gate(rows, cfg, rng, B=None) -> dict:
    g = cfg["A1"]["harness_gate"]
    fam = cfg["A1"]["family_rivals"]
    ref = select(rows, b_spec=fam, **g["reference"])
    er_all = select(rows, phase=cfg["A1"]["phase"], arm=g["arm"], b_spec=fam)
    if not er_all or not ok_rows(ref):
        return dict(status="incompleta", reason="faltan filas de e_real o de la referencia d")
    per_D, fails, pending = [], [], False
    for D in sorted({r["delay_D"] for r in er_all}):
        er = select(er_all, delay_D=D)
        ct = contrast(er, ref, cfg["metrics"]["primary"], cfg, rng, B, None)
        ok_ci = ct["ci"] is not None and ct["ci"][0] <= 0 <= ct["ci"][1]
        mism = max(r["ereal_mismatch_frames"] for r in er)
        conc = [r.get("cmd_concordance") for r in ok_rows(er)]
        if any(v is None for v in conc):
            pending = True
            conc_ok = None
        else:
            conc_ok = min(conc) >= g["min_command_concordance"]
        okD = ok_ci and mism <= g["max_ereal_mismatch_frames"] and conc_ok is not False
        if not okD:
            fails.append(D)
        per_D.append(dict(delay_D=D, delta=ct["delta"], ci=ct["ci"], ci_contains_zero=ok_ci,
                          max_mismatch_frames=mism, concordance_ok=conc_ok))
    status = "falla" if fails else ("incompleta" if pending else "pasa")
    return dict(status=status, per_D=per_D, failed_D=fails,
                note="sin cmd_concordance en las filas la puerta queda «incompleta» (no está en el esquema de 04 §8)")


# ---------------------------------------------------------------- E3: cribado
def analyze_E3_screen(rows, cfg, B=None, seed=None) -> dict:
    c = cfg["E3_cribado"]
    if not c.get("b_star"):
        raise ValueError("prereg_config.E3_cribado.b_star es null: se fija en el sello E3-0 antes de analizar")
    rng = np.random.default_rng(cfg["bootstrap"]["seed"] if seed is None else seed)
    sc = select(rows, phase=c["phase"], b_spec=c["rivals"])
    op = operational(sc, cfg)
    memo, res = {}, {}
    for D in c["delays"]:
        T = select(sc, arm=c["b_star"], delay_D=D)
        Ct = select(sc, arm=c["control_arm"], delay_D=D)
        ct = contrast(T, Ct, cfg["metrics"]["primary"], cfg, rng, B, memo, keys=(f"b|{D}", f"ctl|{D}"))
        ct["invalid_arm"] = _arm_invalid(op, c["phase"], c["b_star"]) or _arm_invalid(op, c["phase"], c["control_arm"])
        res[D] = ct
    selected = select_D(res, c)
    s2 = c["S2"]
    s2res = []
    for D in s2["delays"]:
        T = select(sc, arm=s2["arm"], delay_D=D)
        Ct = select(sc, arm=s2["control_arm"], delay_D=D)
        ct = contrast(T, Ct, cfg["metrics"]["primary"], cfg, rng, B, memo, keys=(f"or|{D}", f"ctl|{D}"))
        ct["delay_D"] = D
        ct["positive"] = bool(ct["delta"] is not None and ct["delta"] > 0 and ct["p_greater"] < s2["alpha_one_sided"])
        s2res.append(ct)
    s2_stop = not any(r["positive"] for r in s2res)
    return dict(stage="E3_cribado", b_star=c["b_star"], contrasts={str(D): v for D, v in res.items()},
                confirmed_D=[] if s2_stop else selected, selected_before_S2=selected,
                S2=dict(contrasts=s2res, stop=s2_stop), operational=op, table=cell_table(sc),
                noise=noise_estimates(sc))


def select_D(res: dict, c: dict) -> list:
    """D = always_confirm siempre; de select_from, la de menor p unilateral si p < α₁ y Δ̂ > 0 (máx. max_selected)."""
    out = list(c["always_confirm"])
    cand = [(res[D]["p_greater"], D) for D in c["select_from"]
            if D in res and res[D]["delta"] is not None and res[D]["delta"] > 0 and not res[D].get("invalid_arm")
            and res[D]["p_greater"] < c["alpha_select_one_sided"]]
    cand.sort()
    out += [D for _, D in cand[: c["max_selected"]]]
    return out


# ---------------------------------------------------------------- E3: confirmación
def est_r(treat_rows, ctrl_rows, metric, cfg, rng, B=None, unit="ckpt_id", df=None) -> dict:
    """EST-R: medias por checkpoint (macro por estrato), t con df = S_T + S_C − 2 y bootstrap jerárquico."""
    strata_keys = cfg["metrics"]["macro_strata"]
    B = B or cfg["bootstrap"]["replicas"]

    def by_unit(rows):
        d = defaultdict(list)
        for r in ok_rows(rows):
            d[r.get(unit)].append(r)
        if None in d:
            raise S.SchemaError(f"EST-R exige el campo {unit} en todas las filas")
        return d

    uT, uC = by_unit(treat_rows), by_unit(ctrl_rows)
    if len(uT) < 2 or len(uC) < 2:
        return dict(delta=None, p_two=None, ci=None, n_units=(len(uT), len(uC)))

    def unit_mean(rs):
        g = Group(rs, metric, strata_keys)
        return float(np.mean(list(g.means().values())))

    mT = np.array([unit_mean(v) for _, v in sorted(uT.items())])
    mC = np.array([unit_mean(v) for _, v in sorted(uC.items())])
    delta = float(mT.mean() - mC.mean())
    dof = df if df is not None else len(mT) + len(mC) - 2
    sp2 = ((len(mT) - 1) * mT.var(ddof=1) + (len(mC) - 1) * mC.var(ddof=1)) / (len(mT) + len(mC) - 2)
    se = math.sqrt(sp2 * (1 / len(mT) + 1 / len(mC)))
    t = delta / se if se > 0 else (math.inf if delta else 0.0)
    p_two = float(2 * stats.t.sf(abs(t), dof))
    tc = stats.t.ppf(1 - (1 - cfg["bootstrap"]["ci_level"]) / 2, dof)
    # bootstrap jerárquico: checkpoints con reemplazo y, dentro de cada uno, bloques (Rao-Wu)
    def hier(units):
        keys = sorted(units)
        reps_u = {k: np.mean(list(Group(units[k], metric, strata_keys).replicates(B, rng).values()), axis=0)
                  for k in keys}
        idx = rng.integers(0, len(keys), size=(B, len(keys)))
        M = np.stack([reps_u[k] for k in keys], 1)
        return np.take_along_axis(M, idx, 1).mean(1)
    rep = hier(uT) - hier(uC)
    alpha = 1 - cfg["bootstrap"]["ci_level"]
    return dict(delta=delta, t=t, df=dof, p_two=p_two, ci_t=[delta - tc * se, delta + tc * se],
                ci=[float(np.quantile(rep, alpha / 2)), float(np.quantile(rep, 1 - alpha / 2))],
                n_units=(len(mT), len(mC)), unit_means_treat=mT.tolist(), unit_means_ctrl=mC.tolist(),
                leave_extreme_out=_leave_extreme(mT, mC))


def _leave_extreme(mT, mC) -> dict:
    """Sensibilidad «sin la semilla extrema» (05 §10): quita la unidad más alejada de la media de su brazo."""
    def drop(m):
        return np.delete(m, int(np.argmax(np.abs(m - m.mean())))) if len(m) > 2 else m
    a, b = drop(mT), drop(mC)
    return dict(delta=float(a.mean() - b.mean()), n_units=(len(a), len(b)))


def analyze_E3_confirm(rows, cfg, confirmed_D, b_star=None, include_hp18=None, B=None, seed=None) -> dict:
    c = cfg["E3_confirmacion"]
    v = c["verdict"]
    b_star = b_star or cfg["E3_cribado"].get("b_star")
    if not b_star:
        raise ValueError("b_star sin fijar (sello E3-0)")
    rng = np.random.default_rng(cfg["bootstrap"]["seed"] if seed is None else seed)
    cf = select(rows, phase=c["phase"])
    op = operational(cf, cfg)
    arm_of = lambda name: b_star if name == "b_star" else name  # noqa: E731
    hyps = []
    memo = {}
    for D in confirmed_D:
        for name, h in c["hypotheses"].items():
            T = select(cf, arm=arm_of(h["treatment"]), delay_D=D, b_spec=c["rivals"])
            Ct = select(cf, arm=arm_of(h["control"]), delay_D=D, b_spec=c["rivals"])
            invalid = _arm_invalid(op, c["phase"], arm_of(h["treatment"])) or _arm_invalid(op, c["phase"],
                                                                                            arm_of(h["control"]))
            if h["estimand"] == "EST-R":
                if not ok_rows(T) or not ok_rows(Ct):
                    hyps.append(dict(name=name, delay_D=D, missing=True, invalid_arm=invalid))
                    continue
                mm = est_r(T, Ct, cfg["metrics"]["primary"], cfg, rng, B, h["unit"], h.get("t_df"))
                mw = est_r(T, Ct, cfg["metrics"]["coprimary"], cfg, rng, B, h["unit"], h.get("t_df"))
                pm = mm["p_two"]
            else:
                mm = contrast(T, Ct, cfg["metrics"]["primary"], cfg, rng, B, memo,
                              keys=(f"{arm_of(h['treatment'])}|{D}", f"{arm_of(h['control'])}|{D}"))
                mw = contrast(T, Ct, cfg["metrics"]["coprimary"], cfg, rng, B, memo,
                              keys=(f"{arm_of(h['treatment'])}|{D}", f"{arm_of(h['control'])}|{D}"))
                pm = mm["p_two"]
            p_eff = None if invalid else p_effective(mm["delta"], pm, h["sided"])
            hyps.append(dict(name=name, delay_D=D, estimand=h["estimand"], margin=mm, win=mw, p_margin=p_eff,
                             invalid_arm=invalid))
    hp18 = c["HP-18"]
    if include_hp18 if include_hp18 is not None else hp18["delay_D"] in confirmed_D:
        T = select(cf, arm=b_star, delay_D=hp18["delay_D"], b_spec=hp18["rival"])
        Ct = select(cf, arm=hp18["control"], delay_D=hp18["delay_D"], b_spec=hp18["rival"])
        if ok_rows(T) and ok_rows(Ct):
            mm = contrast(T, Ct, cfg["metrics"]["primary"], cfg, rng, B, None)
            mw = contrast(T, Ct, cfg["metrics"]["coprimary"], cfg, rng, B, None)
            hyps.append(dict(name="HP-18", delay_D=hp18["delay_D"], estimand="EST-P", margin=mm, win=mw,
                             p_margin=p_effective(mm["delta"], mm["p_two"], hp18["sided"])))
    live = [h for h in hyps if not h.get("missing")]
    hm = confirm_family([h["p_margin"] for h in live], c["holm_alpha"])
    for h, rej, padj in zip(live, hm["reject"], hm["p_adj"]):
        h["holm_reject_margin"], h["p_adj"] = rej, padj
        h["verdict"] = verdict_E3(h, v)
        if h["name"] == "HP-2":
            # HP-2 sobre la victoria (05 §11): Holm con el mismo m sobre la p de victoria por semillas.
            pw = h["win"]["p_two"]
            m = hm["m"]
            rank_ok = pw is not None and h["win"]["delta"] is not None and min(1.0, m * pw) <= c["holm_alpha"]
            h["hp2_kills_line"] = bool(rank_ok and h["win"]["delta"] >= v["hp2_kill_win"])
            h["b_not_worse_than_c"] = bool(h["win"]["ci"] is not None and h["win"]["ci"][1] < v["hp2_not_worse_win"])
    return dict(stage="E3_confirmacion", b_star=b_star, confirmed_D=list(confirmed_D), hypotheses=hyps, holm=hm,
                operational=op, table=cell_table(cf), noise=noise_estimates(cf),
                note="HP-2: la regla «mata la línea» usa la p de victoria por semillas con Bonferroni al m de la "
                     "familia (cota conservadora del paso de Holm); interpretación de T-07, ver README")


def p_effective(delta, p_two, sided: str):
    """p que entra en la Holm de la confirmación según el lado preregistrado de la hipótesis."""
    if delta is None or p_two is None:
        return None
    if sided == "two_sided_positive_only":
        return p_two if delta > 0 else 1.0
    if sided == "two_sided":
        return p_two
    raise ValueError(sided)


def confirm_family(p_eff: list, alpha: float) -> dict:
    """Familia de la confirmación (todas las D confirmadas juntas): Holm sobre las p efectivas del margen."""
    return holm(p_eff, alpha)


def verdict_E3(h: dict, v: dict) -> str:
    """Veredicto de 05 §11 para una hipótesis EST-P (también se aplica a HP-2 sobre el margen)."""
    mm, mw = h["margin"], h["win"]
    if mm.get("delta") is None or mw.get("delta") is None:
        return "no_evaluable"
    win_ok = mw["delta"] >= v["win_min_effect"] and mw["ci"] is not None and mw["ci"][0] > 0
    if h.get("holm_reject_margin") and mm["delta"] >= v["margin_min_effect"]:
        return "mejora" if win_ok else "mejora_solo_en_margen"
    em, ew = v["equivalence_margin"], v["equivalence_win"]
    if (mm["ci"] is not None and -em < mm["ci"][0] and mm["ci"][1] < em and
            mw["ci"] is not None and -ew < mw["ci"][0] and mw["ci"][1] < ew):
        return "sin_efecto"
    return "inconcluso"


def reestimate_n(sigma_hat: float, rho_b_hat: float, cfg) -> dict:
    """05 §8: n = max(n_min, round_to·⌈n*/round_to⌉) con tope n_max; n* = 2 (z_{1−α/(2m)} + z_pot)² σ̂²(1+ρ̂_b)/δ²."""
    r = cfg["E3_confirmacion"]["reestimation"]
    za = stats.norm.ppf(1 - r["alpha_two_sided"] / (2 * r["holm_m"]))
    zb = stats.norm.ppf(r["power"])
    n_star = 2 * (za + zb) ** 2 * sigma_hat ** 2 * (1 + max(rho_b_hat, 0.0)) / r["delta"] ** 2
    n = max(r["n_min"], r["round_to"] * math.ceil(n_star / r["round_to"]))
    return dict(n_star=n_star, n=min(n, r["n_max"]), capped=n > r["n_max"])


def stops_summary(results: dict) -> dict:
    """Paradas de 05 §11 a partir de los resultados de cada etapa disponibles."""
    out = {}
    if "A0" in results:
        a0 = results["A0"]
        out["A0_S1"] = a0["S1"]["stop"]
        out["arnes_A0"] = [g["name"] for g in a0["harness_gates"] if g["status"] == "falla"]
    if "A1" in results:
        out["A1_muerte"] = results["A1"]["verdict"] == "muerte"
        out["arnes_A1"] = results["A1"]["harness_gate"]["status"] == "falla"
    if "E3_cribado" in results:
        out["cribado_S2"] = results["E3_cribado"]["S2"]["stop"]
    inval = []
    for st in results.values():
        inval += [k for k, v in st.get("operational", {}).items() if v["invalid"]]
    out["operativa_brazos_invalidos"] = inval
    out["integridad"] = "no evaluable desde las filas (apertura de la reserva o cambio de checkpoint tras su sello)"
    return out


def run_stage(rows, stage: str, cfg: dict, **kw) -> dict:
    v = S.validate_rows(rows)
    if stage == "A0":
        res = analyze_A0(rows, cfg, kw.get("B"))
    elif stage == "A1":
        res = analyze_A1(rows, cfg, kw.get("n_per_cell"), kw.get("B"))
    elif stage == "E3_cribado":
        res = analyze_E3_screen(rows, cfg, kw.get("B"))
    elif stage == "E3_confirmacion":
        res = analyze_E3_confirm(rows, cfg, kw["confirmed_D"], B=kw.get("B"))
    else:
        raise ValueError(stage)
    res["validation"] = dict(n=v["n"], broken_pairs=len(v["broken_pairs"]), broken_detail=v["broken_pairs"][:50])
    res["config_status"] = cfg.get("status")
    return res


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--stage", required=True, choices=["A0", "A1", "E3_cribado", "E3_confirmacion"])
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--n-per-cell", type=int, default=None)
    ap.add_argument("--confirmed-D", default="")
    ap.add_argument("--replicas", type=int, default=None, help="solo para pruebas; el preregistro fija 10.000")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    rows = S.read_jsonl(a.rows)
    res = run_stage(rows, a.stage, cfg, n_per_cell=a.n_per_cell, B=a.replicas,
                    confirmed_D=[int(x) for x in a.confirmed_D.split(",") if x])
    txt = json.dumps(res, indent=1, ensure_ascii=False, default=_json_default)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(txt)
    else:
        print(txt)
    return res


if __name__ == "__main__":
    main()
