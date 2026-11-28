"""Códec común C* para comparar q propio con q de políticas publicadas (ruta_sota/02_MODELO_DEL_RIVAL_Q.md §9.3).

PROPUESTA de 02, implementada solo como proyección pura (numpy); los adaptadores de Faynt/MIMIC/Phillip
(`q_external.py`) son trabajo posterior y no existen.

- Botones: los 8 bits digitales en el orden de E0 (A, B, X, Y, Z, L, R, D_UP), sin cambios.
- Stick principal: rejilla 17×17 de slippi-ai (`axis_spacing=16` sobre [0, 1]). Un valor crudo x ∈ [−80, 80]
  (rejilla 1/80) se lleva a u = (x/80 + 1)/2 ∈ [0, 1] y a la celda round(16·u) con redondeo hacia arriba en el .5,
  de modo que cada celda 1/80 cae en exactamente una celda de C*.
- C-stick: 5 clases (0 neutro, 1 derecha, 2 arriba, 3 izquierda, 4 abajo), con la zona muerta de
  `pilot/e0/predictability.zone` (radio 0,3·80) y cuadrantes centrados en los ejes.
- Proyección de probabilidad: cada categoría fina suma su masa a su celda de C*. La masa OTHER del vocabulario
  top-K se reparte según `other_dist`, la frecuencia en train de las celdas fuera de vocabulario dentro de cada
  celda de C* (si falta o es nula, uniforme). Así la proyección conserva la masa.
"""
from __future__ import annotations

import numpy as np

STICK_AXIS = 17
N_STICK = STICK_AXIS * STICK_AXIS
N_CSTICK = 5
DEAD = 0.3 * 80


def stick_axis_cell(x) -> np.ndarray:
    u = (np.asarray(x, np.float64) / 80.0 + 1.0) / 2.0
    return np.clip(np.floor(u * (STICK_AXIS - 1) + 0.5), 0, STICK_AXIS - 1).astype(np.int64)


def stick_cell(x, y) -> np.ndarray:
    """Celda C* del stick principal (0..288) para coordenadas crudas en [−80, 80]."""
    return stick_axis_cell(x) * STICK_AXIS + stick_axis_cell(y)


def cstick_class(x, y, dead=DEAD) -> np.ndarray:
    """Clase C* del C-stick: 0 neutro (r < dead), 1..4 = derecha, arriba, izquierda, abajo."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ang = (np.degrees(np.arctan2(y, x)) + 360 + 45) % 360
    return np.where(np.hypot(x, y) < dead, 0, 1 + (ang // 90).astype(np.int64))


def decode_vocab_cells(cells) -> tuple[np.ndarray, np.ndarray]:
    """Códigos de celda del vocabulario E0 ((x+80)·161 + (y+80)) -> (x, y) crudos."""
    c = np.asarray(cells, np.int64)
    return c // 161 - 80, c % 161 - 80


def cell_map(vocab_cells, kind) -> np.ndarray:
    """Índice C* de cada categoría fina del vocabulario (sin OTHER). kind = 'stick' | 'cstick'."""
    x, y = decode_vocab_cells(vocab_cells)
    return stick_cell(x, y) if kind == "stick" else cstick_class(x, y)


def project(probs, vocab_cells, kind, other_dist=None) -> np.ndarray:
    """probs [n, K+1] sobre (vocabulario top-K, OTHER al final) -> [n, |C*|]. Determinista y conserva la masa."""
    P = np.asarray(probs, np.float64)
    n_out = N_STICK if kind == "stick" else N_CSTICK
    K = len(vocab_cells)
    if P.shape[1] != K + 1:
        raise ValueError(f"se esperan {K + 1} clases (vocabulario + OTHER), hay {P.shape[1]}")
    od = np.zeros(n_out) if other_dist is None else np.asarray(other_dist, np.float64)
    od = np.full(n_out, 1.0 / n_out) if od.sum() <= 0 else od / od.sum()
    M = np.zeros((K, n_out))
    M[np.arange(K), cell_map(vocab_cells, kind)] = 1.0
    return P[:, :K] @ M + P[:, K:K + 1] * od[None, :]


def other_distribution(out_of_vocab_x, out_of_vocab_y, kind) -> np.ndarray:
    """Frecuencia en train de las celdas C* de los mandos fuera de vocabulario (para repartir OTHER)."""
    n_out = N_STICK if kind == "stick" else N_CSTICK
    idx = stick_cell(out_of_vocab_x, out_of_vocab_y) if kind == "stick" else \
        cstick_class(out_of_vocab_x, out_of_vocab_y)
    c = np.bincount(np.asarray(idx, np.int64), minlength=n_out).astype(np.float64)
    return c / c.sum() if c.sum() else c
