"""Partidas sintéticas para probar pilot/e3 (sin ningún dato de juego).

- `normal_rows`: el modelo de ruta_sota/anexos/R5_power_a0a1.py y R5_power_e3.py: margen de stocks normal con sd σ
  por partida (continuo), ρ_b dentro del par pair_id (componente común), victorias binomiales aparte. Estas filas
  NO pasan el validador (el margen no es entero); se analizan con las funciones internas de analysis.py.
- `valid_rows`: filas que cumplen el esquema de 04 §8 (margen entero en −4..4, score con el desempate de la granja),
  para las pruebas de esquema y de casos límite.

Diseño de la granja: los partidos 2k y 2k+1 comparten escenario (STAGES[(k) % 6]) y cambian de puerto.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import schema as S  # noqa: E402

STAGES = list(S.STAGES)


def _base(phase, arm, D, b_spec, g, run_id, cell_id, seed_base, a_char="FOX"):
    return dict(run_id=run_id, cell_id=cell_id, game_index=g, pair_id=g // 2, phase=phase, arm=arm, delay_D=D,
                delay_form="action", own=arm == "a_own", K=None, k_rule=None, a_spec="faynt:10M-Arena",
                b_spec=b_spec, a_char=a_char, b_char="FOX", a_port=1 + g % 2, b_native_delay=None,
                stage=STAGES[(g // 2) % len(STAGES)], seed=seed_base + g, ucf=True,
                ereal_mismatch_frames=0 if arm == "e_real" else None, backend="farm", deadline_ms=None,
                missed_pct=None, p99_latency_ms=None, fallback_counts=None, weights={}, code={}, status="ok",
                wall_s=1.0, host="h")


def normal_rows(phase, arm, D, b_spec, n, mu, sigma, rng, rho_b=0.0, p_win=None, cell_id=None):
    """n partidas de una celda con margen ~ N(mu, σ²), correlación ρ_b dentro del par y victoria ~ Bernoulli(p_win)."""
    cell_id = cell_id or f"{phase}|{arm}|{D}|{b_spec}"
    pair = rng.normal(0, 1, (n + 1) // 2)
    rows = []
    for g in range(n):
        m = mu + sigma * (np.sqrt(rho_b) * pair[g // 2] + np.sqrt(1 - rho_b) * rng.normal())
        r = _base(phase, arm, D, b_spec, g, "synth", cell_id, 0)
        win = (rng.random() < p_win) if p_win is not None else (m > 0)
        r.update(stock_margin=float(m), score=1.0 if win else 0.0, stocks_a=0, stocks_b=0, percent_a=0.0,
                 percent_b=0.0, frames=1, timeout=False)
        rows.append(r)
    return rows


def valid_rows(phase, arm, D, b_spec, n, rng, mu=0.0, sigma=2.0, run_id="run", cell_id=None, seed_base=1000,
               a_char="FOX", start=0, **over):
    """Filas válidas: margen entero recortado a −4..4; empate de stocks -> al tiempo, decide el porcentaje."""
    cell_id = cell_id or f"{phase}|{arm}|{D}|{b_spec}|{a_char}"
    rows = []
    for g in range(start, start + n):
        m = int(np.clip(np.round(rng.normal(mu, sigma)), -4, 4))
        r = _base(phase, arm, D, b_spec, g, run_id, cell_id, seed_base, a_char)
        if m > 0:
            sa, sb, pa, pb, to = m, 0, float(rng.integers(0, 150)), 0.0, False
        elif m < 0:
            sa, sb, pa, pb, to = 0, -m, 0.0, float(rng.integers(0, 150)), False
        else:
            sa = sb = int(rng.integers(1, 5))
            pa, pb, to = float(rng.integers(0, 150)), float(rng.integers(0, 150)), True
        r.update(stocks_a=sa, stocks_b=sb, percent_a=pa, percent_b=pb, stock_margin=sa - sb,
                 score=S.farm_score(sa, sb, pa, pb), frames=10000, timeout=to)
        r.update(over)
        rows.append(r)
    return rows


def set_wins(rows, k):
    """Fuerza exactamente k victorias (score = 1, margen 1) y el resto derrotas (margen −1), con filas válidas."""
    for i, r in enumerate(rows):
        w = i < k
        r.update(stocks_a=1 if w else 0, stocks_b=0 if w else 1, percent_a=10.0, percent_b=10.0,
                 stock_margin=1 if w else -1, score=1.0 if w else 0.0, timeout=False)
    return rows
