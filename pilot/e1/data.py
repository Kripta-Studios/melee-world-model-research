"""Carga de datos de E1 a tensores y construcción de ventanas sin fuga del futuro.

Convención (E0, verificada en adapter_checks): la fila f = estado post-frame f + mando de f (ya aplicado).
- Historia de un ancla f: filas f-H+1..f (estado y mandos).
- W0-S: objetivo x_{f+1} dado historia + u_{f+1} (de ambos; teacher forcing).
- Directo (P2): objetivo x_{f+h} dado historia + u_{f+1..f+h}.
- q: mando del rival en f+h (h ∈ {1,7,13}); BC: mando propio en f+1. Nunca entra la fila f+1 en la entrada.
- Régimen I_human: el mando del rival (ranura 1) se borra en TODA la historia y se marca como no visible.
Perspectiva: la ranura 0 es "yo" y la 1 el rival; `persp()` intercambia puertos por muestra.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1common as E  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import common as C  # noqa: E402


def load_cache(cache_dir: str, allow_test: bool = False, context: str = "", splits=("train", "val"),
               max_games: dict | None = None, projectiles_path: str | None = None,
               independent_test_seal: str | None = None, cache_integrity: str | None = None,
               opening_record: str | None = None):
    """-> (arrs memmap por campo, games filtradas). Guarda anti-test (recalcula el split por hash)."""
    with open(os.path.join(cache_dir, "index.json"), encoding="utf-8") as fh:
        idx = json.load(fh)
    if idx.get("split_key") != E.SPLIT_KEY:
        raise E.TestSplitAccess(f"caché con split {idx.get('split_key')} (se espera {E.SPLIT_KEY})")
    games = idx["games"]
    test_games = [g for g in games if g.get("split") == "test"]
    if test_games:
        if not allow_test or not independent_test_seal or not opening_record:
            raise E.TestSplitAccess("todo test anterior está retirado; falta sello de cohorte independiente")
        import independent_test as IT
        IT.verify_opening(opening_record, seal_path=independent_test_seal, cache_dir=cache_dir)
        seal, verified_idx = IT.verify_cache(cache_dir, independent_test_seal, cache_integrity)
        if verified_idx != idx:
            raise E.TestSplitAccess("index de caché cambió durante la verificación")
        E.assert_split_allowed([g for g in games if g.get("split") != "test"], allow_test=False,
                               split_rows=E.read_split_rows())
        E.log_test_access(context or f"load_cache_independent:{cache_dir}", len(test_games))
    else:
        E.assert_split_allowed(games, allow_test=False, context=context or f"load_cache:{cache_dir}",
                               split_rows=E.read_split_rows())
    games = [g for g in games if g["split"] in splits]
    if max_games:
        out = []
        for sp in splits:
            gs = sorted([g for g in games if g["split"] == sp], key=lambda g: g["sha1"])
            lim = max_games.get(sp, 0)
            out += gs[:lim] if lim else gs
        games = out
    arrs = {f: np.load(os.path.join(cache_dir, f + ".npy"), mmap_mode="r") for f in C.ALL_FIELDS}
    projectile_path = projectiles_path or os.path.join(cache_dir, "projectiles.npy")
    if os.path.exists(projectile_path):
        side_index_path = os.path.join(os.path.dirname(os.path.abspath(projectile_path)), "index.json")
        if not os.path.exists(side_index_path):
            raise FileNotFoundError(f"sidecar de proyectiles sin index.json adyacente: {side_index_path}")
        with open(side_index_path, encoding="utf-8") as fh:
            side_idx = json.load(fh)
        identity = lambda rows: [(g["sha1"], g["split"], int(g["start"]), int(g["n"])) for g in rows]  # noqa: E731
        if identity(side_idx.get("games", [])) != identity(idx["games"]):
            raise ValueError("el índice del sidecar de proyectiles no coincide exactamente con la caché base")
        projectiles = np.load(projectile_path, mmap_mode="r")
        expected_shape = (sum(int(g["n"]) for g in idx["games"]), E.ITEM_SLOTS, E.ITEM_DIM)
        if projectiles.shape != expected_shape:
            raise ValueError(f"shape de sidecar incoherente: {projectiles.shape} != {expected_shape}")
        arrs["projectiles"] = projectiles
    return arrs, games


def subset_train(games: list[dict], frac: float) -> list[dict]:
    """Subconjunto anidado preregistrado: bucket A6 < umbral_train * fracción."""
    tr = [g for g in games if g["split"] == "train"]
    if frac >= 1.0:
        return tr
    return [g for g in tr if E.SP.bucket(g["sha1"]) < E.SPLIT_THRESH[0] * frac]


class Block:
    """Partidas en un tensor contiguo R [N, 2, NC] (en `device`), con su escenario por fila."""

    def __init__(self, arrs, games, device="cpu", keep_view=False):
        N = sum(g["n"] for g in games)
        has_items = "projectiles" in arrs
        R = np.empty((N, 2, E.NC_WITH_ITEMS if has_items else E.NC), np.float32)
        self.games = []
        s = 0
        for g in games:
            v = {k: np.asarray(x[g["start"]:g["start"] + g["n"]]) for k, x in arrs.items()}
            R[s:s + g["n"], :, :E.NC] = E.raw_rows(v)
            if has_items:
                items = np.asarray(v["projectiles"], dtype=np.float32)
                if items.shape != (g["n"], E.ITEM_SLOTS, E.ITEM_DIM):
                    raise ValueError(f"sidecar de proyectiles desalineado para {g['sha1']}: {items.shape}")
                flat = items.reshape(g["n"], -1)
                R[s:s + g["n"], 0, E.ITEM0:] = flat
                R[s:s + g["n"], 1, E.ITEM0:] = flat
            self.games.append(dict(g, lstart=s, view={k: np.array(x) for k, x in v.items()} if keep_view else None))
            s += g["n"]
        self.R = torch.from_numpy(R).to(device)
        st = np.zeros(N, np.int64)
        for g in self.games:
            st[g["lstart"]:g["lstart"] + g["n"]] = E.STAGES.index(g["stage"]) if g["stage"] in E.STAGES else 0
        self.stage = torch.from_numpy(st).to(device)
        self.device = device

    def __len__(self):
        return len(self.R)

    def train_anchors(self, hist: int, h_after: int) -> np.ndarray:
        """Índices globales f con historia hist (f-hist+1 >= inicio) y f+h_after dentro de la partida."""
        return np.concatenate([g["lstart"] + np.arange(hist - 1, g["n"] - h_after) for g in self.games])


def anchors_in_games(blk: Block, anchors: np.ndarray, keep_sha1: set) -> np.ndarray:
    """Subconjunto de anclas globales de `blk` cuya partida está en `keep_sha1` (p. ej. solo V_a).

    Cada ancla pertenece a una sola partida y sus ventanas nunca cruzan partidas (`train_anchors`), así que filtrar
    por partida basta para que ninguna fila de otra partida entre en la pérdida."""
    anchors = np.asarray(anchors)
    keep = np.zeros(len(anchors), bool)
    for g in blk.games:
        if g["sha1"] in keep_sha1:
            keep |= (anchors >= g["lstart"]) & (anchors < g["lstart"] + g["n"])
    return anchors[keep]


def gather(R: torch.Tensor, idx: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    """R[idx + k] para k ∈ [lo, hi) -> [B, hi-lo, 2, NC]."""
    off = torch.arange(lo, hi, device=R.device)
    return R[idx[:, None] + off[None, :]]


def persp(x: torch.Tensor, self_port: torch.Tensor) -> torch.Tensor:
    """Pone el puerto `self_port` (por muestra, [B]) en la ranura 0. x [B, ..., 2, F]. Involutiva."""
    # En evaluación oficial Block puede residir en CPU mientras las predicciones ya están en CUDA.
    # La perspectiva es un índice/máscara; se alinea con el tensor transformado, nunca al revés.
    ports = self_port.to(device=x.device)
    sw = ports.bool().view(-1, *([1] * (x.dim() - 1)))
    out = torch.where(sw, x.flip(-2), x)
    if out.shape[-1] >= E.NC_WITH_ITEMS:
        out = out.clone()
        sw_owner = ports.bool().view(-1, *([1] * (out.dim() - 2)))
        for slot in range(E.ITEM_SLOTS):
            base = E.ITEM0 + slot * E.ITEM_DIM
            active = out[..., base + E.ITEM_FIELDS.index("active")] > 0.5
            owner_col = base + E.ITEM_FIELDS.index("owner")
            owner = out[..., owner_col]
            out[..., owner_col] = torch.where(sw_owner & active, 1 - owner, owner)
    return out


def ctrl_with_vis(x: torch.Tensor, regime: str, hide_rival: bool | None = None) -> torch.Tensor:
    """Mandos [.., 2, 14] + visibilidad [.., 2, 1]; en I_human el rival (ranura 1) va a 0 con vis=0."""
    c = x[..., E.CTRL0:E.CTRL0 + E.N_CTRL]
    vis = torch.ones_like(c[..., :1])
    if hide_rival if hide_rival is not None else (regime == "I_human"):
        mask = torch.ones_like(c[..., :1])
        mask[..., 1, :] = 0
        c = c * mask
        vis = vis * mask
    return torch.cat([c, vis], -1)


def hide_rival_rows(win: torch.Tensor, hide) -> torch.Tensor:
    """Borra el mando crudo del rival (ranura 1) en filas [B, .., 2, NC]; hide = bool o tensor bool [B]."""
    if isinstance(hide, bool):
        return apply_regime(win, "I_human" if hide else "I_full")
    w = win.clone()
    keep = (~hide.bool()).to(w.dtype).view(-1, *([1] * (w.dim() - 2)))
    w[..., 1, E.CTRL0:E.CTRL0 + E.N_CTRL] = w[..., 1, E.CTRL0:E.CTRL0 + E.N_CTRL] * keep
    return w


def apply_regime(win: torch.Tensor, regime: str) -> torch.Tensor:
    """Borra el mando del rival en la ventana (I_human). Devuelve copia; I_full no cambia nada."""
    if regime == "I_full":
        return win
    assert regime == "I_human", regime
    w = win.clone()
    w[..., 1, E.CTRL0:E.CTRL0 + E.N_CTRL] = 0
    return w


# ---------------------------------------------------------------- objetivos
def event_labels(prev: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
    """Eventos de 1 paso por jugador [.., 2, 3]: cambio de acción, inicio de hitstun, pérdida de stock."""
    ch = (nxt[..., E.I_ACT] != prev[..., E.I_ACT]).float()
    hs = ((nxt[..., E.I_HS] > 0.5) & (prev[..., E.I_HS] < 0.5)).float()
    st = (nxt[..., E.I_STK] < prev[..., E.I_STK]).float()
    return torch.stack([ch, hs, st], -1)


def event_labels_window(rows: torch.Tensor, f_rel: int, h: int) -> torch.Tensor:
    """Eventos en la ventana (f, f+h] (igual que C.event_masks) a partir de filas [B, L, 2, NC] con f en f_rel."""
    seg = rows[:, f_rel:f_rel + h + 1]
    ch = (seg[:, 1:, :, E.I_ACT] != seg[:, :-1, :, E.I_ACT]).any(1).float()
    hs = ((seg[:, 1:, :, E.I_HS] > 0.5) & (seg[:, :-1, :, E.I_HS] < 0.5)).any(1).float()
    st = (seg[:, -1, :, E.I_STK] < seg[:, 0, :, E.I_STK]).float()
    return torch.stack([ch, hs, st], -1)


class Vocab:
    """Vocabulario de E0 (`floors.Vocab`) en torch: acción -> índice, celdas de stick top-K + OTHER."""

    def __init__(self, voc: dict, device="cpu"):
        self.voc = voc
        self.actions = voc["actions"]
        self.n_act = len(voc["actions"]) + 1
        self.n_st = len(voc["sticks"]) + 1
        self.n_cs = len(voc["csticks"]) + 1
        a = torch.full((65536,), self.n_act - 1, dtype=torch.long)
        a[torch.tensor(voc["actions"])] = torch.arange(len(voc["actions"]))
        s = torch.full((161 * 161,), self.n_st - 1, dtype=torch.long)
        s[torch.tensor(voc["sticks"])] = torch.arange(len(voc["sticks"]))
        c = torch.full((161 * 161,), self.n_cs - 1, dtype=torch.long)
        c[torch.tensor(voc["csticks"])] = torch.arange(len(voc["csticks"]))
        self.a_lut, self.s_lut, self.c_lut = a.to(device), s.to(device), c.to(device)
        self.act_ids = torch.tensor(voc["actions"] + [-1], dtype=torch.float32, device=device)
        self.st_cells = torch.tensor(voc["sticks"] + [-1], dtype=torch.long, device=device)
        self.cs_cells = torch.tensor(voc["csticks"] + [-1], dtype=torch.long, device=device)

    def act(self, a: torch.Tensor) -> torch.Tensor:
        return self.a_lut[a.long().clamp(0, 65535)]

    @staticmethod
    def code(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return (x.long() + 80) * 161 + (y.long() + 80)

    def stick(self, x, y):
        return self.s_lut[self.code(x, y).clamp(0, 161 * 161 - 1)]

    def cstick(self, x, y):
        return self.c_lut[self.code(x, y).clamp(0, 161 * 161 - 1)]

    @staticmethod
    def decode_cell(cell: torch.Tensor):
        return (cell // 161 - 80).float(), (cell % 161 - 80).float()


def q_targets(row: torch.Tensor, V: Vocab, slot: int):
    """Clases del mando del jugador en la ranura `slot` de filas [B, 2, NC] -> (bits [B,8], stick [B], cstick [B])."""
    r = row[:, slot]
    bits = r[:, E.CTRL0:E.CTRL0 + 8]
    st = V.stick(r[:, E.CTRL0 + 8], r[:, E.CTRL0 + 9])
    cs = V.cstick(r[:, E.CTRL0 + 10], r[:, E.CTRL0 + 11])
    return bits, st, cs


def q_act_target(row: torch.Tensor, V: Vocab, slot: int = 1) -> torch.Tensor:
    """Objetivo de q-act (02 §3.3): clase de vocabulario train (+ OTHER) de la acción del jugador en la ranura
    `slot` de filas [B, 2, NC] ya en perspectiva (ranura 1 = rival). Acciones fuera de train -> OTHER."""
    return V.act(row[:, slot, E.I_ACT]).clamp(max=V.n_act - 1)


# ---------------------------------------------------------------- recompensa y retornos (V̂)
GAMMA = 0.5 ** (1 / 480)      # semivida de 8 s (slippi-ai), DESIGN §3.6
DAMAGE_RATIO = 0.01


def rewards_p0(action: np.ndarray, percent: np.ndarray) -> np.ndarray:
    """Recompensa de suma cero desde el puerto 0, receta slippi-ai `reward.compute_rewards` sin términos de modelado
    (reimplementada; slippi-ai 5ada33e9, MIT): r_t = base(p0) - base(p1), base = -(muerte + 0,01·daño).
    Muerte = primer frame con acción <= 0xA. Devuelve [n] con r[0] = 0 (r_t es la transición t-1 -> t)."""
    dying = action <= 0xA                                   # [n, 2]
    death = np.zeros_like(dying, dtype=np.float64)
    death[1:] = (~dying[:-1] & dying[1:])
    dmg = np.zeros_like(death)
    dmg[1:] = np.maximum(percent[1:].astype(np.float64) - percent[:-1], 0)
    base = -(death + DAMAGE_RATIO * dmg)
    return base[:, 0] - base[:, 1]


def discounted_returns(r: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """G_f = Σ_{t>f} γ^{t-f-1} r_t (fin de partida = terminal)."""
    G = np.zeros(len(r) + 1)
    for t in range(len(r) - 1, -1, -1):
        G[t] = (r[t + 1] if t + 1 < len(r) else 0.0) + gamma * G[t + 1]
    return G[:len(r)]


def returns_tensor(blk: Block) -> torch.Tensor:
    """Retornos por fila desde el puerto 0 [N] (el del puerto 1 es el negativo: suma cero)."""
    out = np.zeros(len(blk.R), np.float32)
    R = blk.R.cpu().numpy() if blk.R.is_cuda else blk.R.numpy()
    for g in blk.games:
        s, n = g["lstart"], g["n"]
        r = rewards_p0(R[s:s + n, :, E.I_ACT].astype(np.int64), R[s:s + n, :, 7])   # 7 = percent
        out[s:s + n] = _fast_returns(r)
    return torch.from_numpy(out).to(blk.R.device)


def _fast_returns(r: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """discounted_returns en float32 (bucle simple: ~10 ms por partida; se evita importar scipy)."""
    return discounted_returns(r, gamma).astype(np.float32)
