"""Modelos de E1 (DESIGN §3.2–3.7). Todos comparten el encoder E (`BlockEncoder`) para que los brazos de
representación (E-rand, E0, E0b, E1, E1-S) solo cambien la inicialización y el objetivo.

E: historia de H = 16 frames = 4 bloques de k = 4 frames. Por bloque: tokens (frame, jugador) con rasgos de estado
-> transformer de entidades no causal (SDPA; backend fijado por el llamador) o MLP -> h [d] -> proyector MLP con
BatchNorm (como LeWM) -> z [D]. El encoder NO ve mandos (como el encoder de observaciones de LeWM); las cabezas
reciben además los mandos crudos del último bloque (contrato A4 `ModelState`).

Modelos:
- W0S: paso de 1 frame [historia, u_{f+1} de ambos] -> x_{f+1} de ambos (cabezas por campo + 3 eventos/jugador).
- W0SDirect (P2 de Fast-JEPA): [historia, u_{f+1..f+h}] -> x_{f+h} para h ∈ offsets, en UNA pasada (GRU causal
  sobre la cola de mandos; la salida para h solo depende de u_{<=f+h}).
- QModel: mando del rival (ranura 1) en f+h, h ∈ {1,7,13} (8 bits Bernoulli, stick y C-stick top-K + OTHER).
- BCModel: mando propio (ranura 0) en f+1, mismo códec que q.
- VHat: valor escalar (retorno descontado de la recompensa slippi-ai sin términos de modelado).
- W1L: latente tipo LeWM: z = E(bloque), ARPredictor causal con AdaLN-zero condicionado a los mandos del bloque
  siguiente de ambos, MSE(ẑ, z) + λ·SIGReg(z) sin stop-grad ni EMA; decodificador de campos sobre sg(z).

Simplificaciones declaradas frente a DESIGN §3.3 (se registran en la config): sin proyectiles ni Randall (no están
en la caché), sin canonicalización por espejo, contadores como Δ continuos (sin cabeza de modo), sin ensamble de 5.
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

import e1common as E  # noqa: E402
import lewm_module as LW  # noqa: E402

MODEL_DISC = E.DISC_HEADS + [("hitstun_flag", E.I_HS, 2, 0)]   # cabezas discretas del modelo
N_EV = 3                                                        # cambio de acción, inicio de hitstun, pérdida de stock
STATE_DIM_BASE = 12 + 1 + 1 + 7 + 5 + 3 + 1                     # + embedding de acción
CTRL_DIM = 15                                                   # 14 mandos normalizados + visibilidad


def mlp(din, hid, dout, depth=2):
    layers, d = [], din
    for _ in range(depth):
        layers += [nn.Linear(d, hid), nn.LayerNorm(hid), nn.GELU()]
        d = hid
    layers.append(nn.Linear(d, dout))
    return nn.Sequential(*layers)


def n_params(m: nn.Module, trainable_only=False) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)


# ---------------------------------------------------------------- rasgos
def ctrl_feat(c: torch.Tensor) -> torch.Tensor:
    """Mandos crudos + visibilidad [.., 15] -> normalizados [.., 15]."""
    return torch.cat([c[..., :8], c[..., 8:12] / 80.0, c[..., 12:14] / 140.0, c[..., 14:15]], -1)


def hide_slot1(out: torch.Tensor, hide) -> torch.Tensor:
    """Pone a 0 la ranura 1 (rival) de out [B, .., 2, F]. hide: bool o tensor bool [B] (por muestra)."""
    if isinstance(hide, bool) or hide is None:
        if not hide:
            return out
        out = out.clone()
        out[..., 1, :] = 0
        return out
    keep = (~hide.bool()).to(out.dtype).view(-1, *([1] * (out.dim() - 2)))
    out = out.clone()
    out[..., 1, :] = out[..., 1, :] * keep
    return out


def ctrl_raw_vis(x: torch.Tensor, hide_slot1_=False) -> torch.Tensor:
    """Filas [B, .., 2, NC] -> mandos crudos + visibilidad [B, .., 2, 15]. hide_slot1_ (bool o tensor [B]) borra el
    mando del rival y su visibilidad (régimen I_human / UNK). La visibilidad hace de token de régimen."""
    c = x[..., E.CTRL0:E.CTRL0 + E.N_CTRL]
    out = torch.cat([c, torch.ones_like(c[..., :1])], -1)
    return hide_slot1(out, hide_slot1_)


class Feat(nn.Module):
    """Rasgos de estado por jugador (sin mandos): continuos normalizados, embedding de acción y one-hots."""

    def __init__(self, n_act: int, act_lut: torch.Tensor, mu, sd, emb: int = 32):
        super().__init__()
        self.register_buffer("lut", act_lut.clone().long())
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
        self.emb = nn.Embedding(n_act, emb)
        self.dim = STATE_DIM_BASE + emb

    def forward(self, x):
        cont = (x[..., :12] - self.mu) / self.sd
        a = self.emb(self.lut[x[..., E.I_ACT].long().clamp(0, 65535)])
        oh = lambda col, k: Fn.one_hot(x[..., col].long().clamp(0, k - 1), k).to(cont.dtype)  # noqa: E731
        return torch.cat([cont, a, x[..., E.I_FAC:E.I_FAC + 1], x[..., E.I_AIR:E.I_AIR + 1], oh(E.I_JMP, 7),
                          oh(E.I_STK, 5), oh(E.I_HRT, 3), x[..., E.I_HS:E.I_HS + 1]], -1)


class EncBlock(nn.Module):
    """Bloque transformer pre-norm NO causal (entidades de un bloque); usa la Attention SDPA de le-wm."""

    def __init__(self, d, heads, dim_head, mlp_dim):
        super().__init__()
        self.attn = LW.Attention(d, heads=heads, dim_head=dim_head)
        self.mlp = LW.FeedForward(d, mlp_dim)

    def forward(self, x):
        x = x + self.attn(x, causal=False)
        return x + self.mlp(x)


class BlockEncoder(nn.Module):
    """E: bloque [B, nb, k, 2, NC] (+ escenario [B]) -> (h [B, nb, d], z [B, nb, D])."""

    def __init__(self, feat: Feat, k=4, d=128, D=128, kind="tx", depth=2, heads=4, dim_head=32, mlp_dim=256,
                 proj_hidden=512):
        super().__init__()
        self.feat, self.k, self.d, self.D, self.kind = feat, k, d, D, kind
        self.stage_emb = nn.Embedding(len(E.STAGES), d)
        if kind == "prereg":
            # preregistro E1 (modelos.comun.encoder_E): MLP por entidad -> 1 capa de atención entre entidades
            # (d_ent = 64) -> transformer causal temporal de 2 capas, d = 128, 4 cabezas, sobre los k frames
            de = 64
            self.ent_mlp = mlp(feat.dim, de, de, depth=1)
            self.role = nn.Parameter(torch.zeros(1, 2, de))
            self.ent_attn = EncBlock(de, 4, 16, 2 * de)
            self.ent_out = nn.Linear(2 * de, d)
            self.tpos = nn.Parameter(torch.zeros(1, k, d))
            nn.init.normal_(self.tpos, std=0.02)
            self.temporal = nn.ModuleList([LW.Block(d, 4, d // 4, 4 * d) for _ in range(depth)])
            self.norm = nn.LayerNorm(d)
        elif kind == "tx":
            self.inp = nn.Linear(feat.dim, d)
            self.pos = nn.Parameter(torch.zeros(1, k * 2, d))
            nn.init.normal_(self.pos, std=0.02)
            self.blocks = nn.ModuleList([EncBlock(d, heads, dim_head, mlp_dim) for _ in range(depth)])
            self.norm = nn.LayerNorm(d)
        elif kind == "mlp":
            self.net = mlp(k * 2 * feat.dim, mlp_dim * 2, d, depth=2)
        else:
            raise ValueError(kind)
        self.projector = LW.MLP(d, proj_hidden, D, norm_fn=nn.BatchNorm1d)

    def forward(self, blocks, stage):
        B, nb = blocks.shape[:2]
        f = self.feat(blocks)                                   # [B, nb, k, 2, F]
        st = self.stage_emb(stage)[:, None, :].expand(B, nb, -1).reshape(B * nb, 1, self.d)
        if self.kind == "prereg":
            e = self.ent_mlp(f.reshape(B * nb * self.k, 2, -1)) + self.role          # tokens de entidad
            e = self.ent_attn(e).reshape(B * nb, self.k, -1)                        # [B·nb, k, 2·de]
            t = self.ent_out(e) + self.tpos + st
            for blk in self.temporal:                                               # causal en el tiempo
                t = blk(t)
            h = self.norm(t)[:, -1]                                                 # último frame del bloque
        elif self.kind == "tx":
            t = self.inp(f.reshape(B * nb, self.k * 2, -1)) + self.pos + st
            for blk in self.blocks:
                t = blk(t)
            h = self.norm(t).mean(1)
        else:
            h = self.net(f.reshape(B * nb, -1)) + st[:, 0]
        z = self.projector(h)
        return h.reshape(B, nb, -1), z.reshape(B, nb, -1)


class Prereg16Encoder(nn.Module):
    """Alternativa aislada: 2 jugadores + 4 proyectiles y atención causal sobre los 16 frames."""

    def __init__(self, feat: Feat, hist=16, d=128, D=128, depth=2, proj_hidden=512):
        super().__init__()
        assert hist == 16, "prereg16 fija H=16"
        self.feat, self.k, self.hist, self.d, self.D, self.kind = feat, 4, hist, d, D, "prereg16"
        de = 64
        self.player_mlp = mlp(feat.dim, de, de, depth=1)
        self.item_type = nn.Embedding(512, 16)
        self.register_buffer("item_cont_scale", torch.tensor([100.0, 100.0, 20.0, 20.0]))
        self.item_mlp = mlp(1 + 2 + 16 + 4, de, de, depth=1)
        self.role = nn.Parameter(torch.zeros(1, 1, 6, de))
        self.entity_attn = EncBlock(de, 4, 16, 2 * de)
        self.entity_out = nn.Linear(6 * de, d)
        self.stage_emb = nn.Embedding(len(E.STAGES), d)
        self.tpos = nn.Parameter(torch.zeros(1, hist, d))
        nn.init.normal_(self.tpos, std=0.02)
        self.temporal = nn.ModuleList([LW.Block(d, 4, d // 4, 4 * d) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.projector = LW.MLP(d, proj_hidden, D, norm_fn=nn.BatchNorm1d)

    def encode_frames(self, win, stage):
        """Devuelve [B,16,d]; por máscara causal, la salida t no ve filas posteriores."""
        B, H = win.shape[:2]
        assert H == self.hist, (H, self.hist)
        assert win.shape[-1] >= E.NC_WITH_ITEMS, "prereg16 exige cuatro slots de proyectil anexados"
        players = self.player_mlp(self.feat(win[..., :E.NC]))
        raw_items = win[..., 0, E.ITEM0:E.NC_WITH_ITEMS].reshape(B, H, E.ITEM_SLOTS, E.ITEM_DIM)
        active = raw_items[..., 0:1]
        owner = Fn.one_hot(raw_items[..., 1].long().clamp(0, 1), 2).to(raw_items.dtype)
        type_emb = self.item_type(raw_items[..., 2].long().clamp(0, self.item_type.num_embeddings - 1))
        cont = raw_items[..., 3:7] / self.item_cont_scale
        items = self.item_mlp(torch.cat([active, owner, type_emb, cont], -1)) * active
        entities = torch.cat([players, items], -2) + self.role
        entities = self.entity_attn(entities.reshape(B * H, 6, -1)).reshape(B, H, -1)
        t = self.entity_out(entities) + self.tpos + self.stage_emb(stage)[:, None]
        for block in self.temporal:
            t = block(t)
        return self.norm(t)

    def forward(self, blocks, stage):
        # Conserva el contrato de BlockEncoder. Los cuatro primeros endpoints salen de la historia inicial.
        # W1-L puede pedir endpoints observados posteriores como targets: cada uno se codifica con su ventana
        # causal H=16 terminada en ese endpoint. Nunca se incorpora una fila posterior al endpoint codificado.
        B, nb, k = blocks.shape[:3]
        base_nb = self.hist // self.k
        assert k == self.k and nb >= base_nb, blocks.shape
        h_all = self.encode_frames(blocks[:, :base_nb].reshape(B, self.hist, *blocks.shape[3:]), stage)
        hs = [h_all[:, self.k - 1::self.k]]
        for end in range(base_nb, nb):
            window = blocks[:, end - base_nb + 1:end + 1].reshape(B, self.hist, *blocks.shape[3:])
            hs.append(self.encode_frames(window, stage)[:, -1:])
        h = torch.cat(hs, 1)
        z = self.projector(h.reshape(B * nb, self.d)).reshape(B, nb, self.D)
        return h, z


def to_blocks(win: torch.Tensor, k: int) -> torch.Tensor:
    """Ventana [B, H, 2, NC] -> [B, H/k, k, 2, NC] (el último bloque termina en f)."""
    B, H = win.shape[:2]
    assert H % k == 0, (H, k)
    return win.reshape(B, H // k, k, *win.shape[2:])


# ---------------------------------------------------------------- two-hot sobre bins symlog (DreamerV3)
def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


class TwoHot(nn.Module):
    def __init__(self, n_bins=41, lim=5.0):
        super().__init__()
        self.register_buffer("bins", torch.linspace(-lim, lim, n_bins))
        self.n = n_bins

    def target(self, y):
        """y en unidades normalizadas -> distribución two-hot [.., n] sobre symlog(y)."""
        s = symlog(y).clamp(self.bins[0], self.bins[-1])
        pos = (s - self.bins[0]) / (self.bins[1] - self.bins[0])
        lo = pos.floor().long().clamp(0, self.n - 2)
        w_hi = (pos - lo.float()).clamp(0, 1)
        t = torch.zeros(*y.shape, self.n, device=y.device, dtype=torch.float32)
        t.scatter_(-1, lo[..., None], (1 - w_hi)[..., None])
        t.scatter_add_(-1, (lo + 1)[..., None], w_hi[..., None])
        return t

    def loss(self, logits, y):
        return -(self.target(y) * Fn.log_softmax(logits.float(), -1)).sum(-1)

    def mean(self, logits):
        return (Fn.softmax(logits.float(), -1) * symexp(self.bins)).sum(-1)


# ---------------------------------------------------------------- base de tareas sobre E
class TaskBase(nn.Module):
    """E sobre la historia + mandos del último bloque + escenario -> tronco MLP. Subclases añaden cabezas."""

    def __init__(self, enc: BlockEncoder, hist=16, hid=512, extra_in=0, trunk_depth=2):
        super().__init__()
        self.enc, self.hist = enc, hist
        self.nb = hist // enc.k
        din = self.nb * enc.D + enc.k * 2 * CTRL_DIM + len(E.STAGES) + extra_in
        self.trunk = mlp(din, hid, hid, depth=trunk_depth)
        self.hid = hid
        self.freeze_encoder = False

    def encode(self, win, stage, hide_rival_ctrl: bool):
        """win [B, H, 2, NC] (ya en perspectiva: ranura 0 = yo). Devuelve (rasgo del tronco de entrada, h, z)."""
        if self.freeze_encoder:
            self.enc.eval()
            with torch.no_grad():
                h, z = self.enc(to_blocks(win, self.enc.k), stage)
        else:
            h, z = self.enc(to_blocks(win, self.enc.k), stage)
        last = ctrl_feat(ctrl_raw_vis(win[:, -self.enc.k:], hide_rival_ctrl))
        x = torch.cat([z.reshape(len(win), -1), last.reshape(len(win), -1),
                       Fn.one_hot(stage, len(E.STAGES)).to(z.dtype)], -1)
        return x, h, z


class StateHeads(nn.Module):
    """Cabezas por jugador: acción, discretos, Δ continuos (two-hot o Huber) y eventos."""

    def __init__(self, din, n_act, cont_head="twohot", n_bins=41):
        super().__init__()
        self.n_act, self.cont_head = n_act, cont_head
        self.twohot = TwoHot(n_bins) if cont_head == "twohot" else None
        nc = 12 * (n_bins if cont_head == "twohot" else 1)
        self.sizes = [n_act] + [k for _, _, k, _ in MODEL_DISC] + [nc, N_EV]
        self.per = sum(self.sizes)
        self.lin = nn.Linear(din, 2 * self.per)

    def forward(self, x):
        out = self.lin(x).reshape(*x.shape[:-1], 2, self.per)
        parts = list(torch.split(out, self.sizes, -1))
        if self.cont_head == "twohot":
            parts[-2] = parts[-2].reshape(*parts[-2].shape[:-1], 12, -1)
        return parts            # [acción, *discretos, cont, eventos], cada uno [.., 2, ...]

    def cont_mean(self, cont):
        return self.twohot.mean(cont) if self.twohot is not None else cont

    def loss(self, parts, prev, nxt, ev, dsd, V, w_change=3.0, dead_mask=True):
        """prev/nxt filas [.., 2, NC]; ev [.., 2, 3]; dsd [12] (o [.., 12]) escala de Δ. -> (pérdida, dict)."""
        ya = V.act(nxt[..., E.I_ACT]).clamp(max=self.n_act - 1)
        chg = (nxt[..., E.I_ACT] != prev[..., E.I_ACT]).float()
        ce = Fn.cross_entropy(parts[0].float().reshape(-1, self.n_act), ya.reshape(-1), reduction="none")
        l_act = (ce * (1 + w_change * chg.reshape(-1))).mean()
        l_disc = 0.0
        for (name, col, k, off), o in zip(MODEL_DISC, parts[1:-2]):
            y = (nxt[..., col].long() + off).clamp(0, k - 1)
            l_disc = l_disc + Fn.cross_entropy(o.float().reshape(-1, k), y.reshape(-1))
        dt = (nxt[..., :12] - prev[..., :12]) / dsd
        if self.twohot is not None:
            lc = self.twohot.loss(parts[-2], dt)                   # [.., 2, 12]
        else:
            lc = Fn.huber_loss(parts[-2].float(), dt, reduction="none")
        if dead_mask:   # jugador muerto (acción <= 0xA): sin pérdida de pos/vel (DESIGN §3.3)
            dead = (nxt[..., E.I_ACT] <= 0xA).float()[..., None]
            m = torch.ones_like(lc)
            m[..., :7] = m[..., :7] * (1 - dead)
            lc = (lc * m).sum() / m.sum().clamp_min(1)
        else:
            lc = lc.mean()
        l_ev = Fn.binary_cross_entropy_with_logits(parts[-1].float(), ev)
        tot = l_act + l_disc + lc + l_ev
        return tot, dict(l_act=l_act.detach(), l_disc=l_disc.detach(), l_cont=lc.detach(), l_ev=l_ev.detach())

    def next_raw(self, last, parts, u_next, V, dsd):
        """Fila predicha (argmax de discretos, media de Δ) a partir de la última fila y los mandos u_next [.., 2, 14]."""
        new = last.clone()
        new[..., :12] = last[..., :12] + self.cont_mean(parts[-2]).to(last.dtype) * dsd
        ai = parts[0].argmax(-1)
        aid = V.act_ids[ai]
        new[..., E.I_ACT] = torch.where(aid >= 0, aid, last[..., E.I_ACT])
        for (name, col, k, off), o in zip(MODEL_DISC, parts[1:-2]):
            new[..., col] = (o.argmax(-1) - off).to(last.dtype)
        new[..., E.CTRL0:E.CTRL0 + E.N_CTRL] = u_next
        # El modelo no tiene cabeza de proyectiles. En el rollout alternativo se marca su ausencia en vez de
        # arrastrar para siempre el sidecar del último frame observado; no se leen proyectiles futuros reales.
        if new.shape[-1] > E.NC:
            new[..., E.NC:] = 0
        return new


class W0S(TaskBase):
    kind = "w0s"

    def __init__(self, enc, n_act, dsd, hist=16, hid=512, cont_head="twohot", n_bins=41):
        super().__init__(enc, hist, hid, extra_in=2 * CTRL_DIM)
        self.register_buffer("dsd", torch.as_tensor(dsd, dtype=torch.float32))
        self.heads = StateHeads(hid, n_act, cont_head, n_bins)

    def forward(self, win, u_next_vis, stage, hide_rival_ctrl=False):
        """win [B,H,2,NC] (perspectiva), u_next_vis [B,2,15] mandos de f+1 con visibilidad -> partes."""
        x, h, z = self.encode(win, stage, hide_rival_ctrl)
        x = torch.cat([x, ctrl_feat(u_next_vis).reshape(len(win), -1)], -1)
        return self.heads(self.trunk(x))


class W0SDirect(TaskBase):
    kind = "w0s_direct"

    def __init__(self, enc, n_act, dsd_h, offsets, hist=16, hid=512, du=128, cont_head="twohot", n_bins=41):
        super().__init__(enc, hist, hid)
        self.offsets = list(offsets)
        self.h_max = max(self.offsets)
        self.register_buffer("dsd_h", torch.as_tensor(dsd_h, dtype=torch.float32))   # [n_off, 12]
        self.u_in = nn.Linear(2 * CTRL_DIM, du)
        self.gru = nn.GRU(du, du, batch_first=True)
        self.off_emb = nn.Embedding(len(self.offsets), hid)
        self.mix = mlp(hid + du, hid, hid, depth=1)
        self.heads = StateHeads(hid, n_act, cont_head, n_bins)

    def forward(self, win, u_seq_vis, stage, hide_rival_ctrl=False):
        """u_seq_vis [B, h_max, 2, 15] = mandos de f+1..f+h_max -> partes con forma [B, n_off, 2, ...]."""
        x, h, z = self.encode(win, stage, hide_rival_ctrl)
        c = self.trunk(x)                                                  # [B, hid]
        B = len(win)
        o, _ = self.gru(self.u_in(ctrl_feat(u_seq_vis).reshape(B, self.h_max, -1)))   # causal en el tiempo
        idx = torch.tensor([h - 1 for h in self.offsets], device=o.device)
        oh = o[:, idx]                                                     # [B, n_off, du]
        y = self.mix(torch.cat([c[:, None].expand(-1, len(self.offsets), -1), oh], -1))
        y = y + self.off_emb.weight[None]
        return self.heads(y)


class CtrlHeads(nn.Module):
    """Códec de mando de E0: 8 botones Bernoulli + stick + C-stick (top-K + OTHER), por horizonte."""

    def __init__(self, din, n_st, n_cs, n_h):
        super().__init__()
        self.sizes = [8, n_st, n_cs]
        self.n_h = n_h
        self.lin = nn.Linear(din, n_h * sum(self.sizes))

    def forward(self, x):
        out = self.lin(x).reshape(len(x), self.n_h, sum(self.sizes))
        return torch.split(out, self.sizes, -1)

    @staticmethod
    def loss(outs, hi, bits, st, cs):
        l = Fn.binary_cross_entropy_with_logits(outs[0][:, hi].float(), bits.float(), reduction="sum") / len(bits)
        return l + Fn.cross_entropy(outs[1][:, hi].float(), st) + Fn.cross_entropy(outs[2][:, hi].float(), cs)


# ---------------------------------------------------------------- q_route: q-seq y q-act (02 §3.2–§4.1)
def hide_rival_ctrl_rows(win: torch.Tensor, hide) -> torch.Tensor:
    """Borra el mando crudo del rival (ranura 1) en TODAS las filas [B, .., 2, NC] (régimen I_human). Equivale a
    `data.hide_rival_rows`; se repite aquí para que la interfaz pública de q (sample_chains, chain_logprob,
    action_probs) aplique el régimen por sí misma aunque el llamador olvide hacerlo."""
    if hide is None or (isinstance(hide, bool) and not hide):
        return win
    w = win.clone()
    if isinstance(hide, bool):
        w[..., 1, E.CTRL0:E.CTRL0 + E.N_CTRL] = 0
        return w
    keep = (~hide.bool()).to(w.dtype).view(-1, *([1] * (w.dim() - 2)))
    w[..., 1, E.CTRL0:E.CTRL0 + E.N_CTRL] = w[..., 1, E.CTRL0:E.CTRL0 + E.N_CTRL] * keep
    return w


def regime_hide(regime):
    """'I_full'/'I_human', bool o tensor bool [B] -> argumento hide de los modelos."""
    if isinstance(regime, str):
        assert regime in ("I_full", "I_human"), regime
        return regime == "I_human"
    return regime


def ctrl_classes(u: torch.Tensor, V):
    """Mandos crudos [.., 14] -> (bits [.., 8] float, clase de stick [..], clase de C-stick [..]) con el códec de q."""
    return u[..., :8].float(), V.stick(u[..., 8], u[..., 9]), V.cstick(u[..., 10], u[..., 11])


def ctrl_step_nll(bits_logit, st_logit, cs_logit, u_true, V) -> torch.Tensor:
    """ℓ_ctrl por elemento (02 §3.3): Σ_8 BCE(bit) + CE(stick) + CE(C-stick). Logits [.., C], u_true [.., 14] -> [..].
    Con reducción media sobre el lote coincide con `CtrlHeads.loss`."""
    bits, st, cs = ctrl_classes(u_true, V)
    l = Fn.binary_cross_entropy_with_logits(bits_logit.float(), bits, reduction="none").sum(-1)
    l = l + Fn.cross_entropy(st_logit.float().reshape(-1, st_logit.shape[-1]), st.reshape(-1),
                             reduction="none").reshape(st.shape)
    return l + Fn.cross_entropy(cs_logit.float().reshape(-1, cs_logit.shape[-1]), cs.reshape(-1),
                                reduction="none").reshape(cs.shape)


def sample_ctrl(bits_logit, st_logit, cs_logit, prev_u, V, gen) -> torch.Tensor:
    """Muestra un mando crudo [B, 14] con el códec de q (mismo orden de sorteos que `evaluate.sample_q`): bits
    Bernoulli, después stick y C-stick categóricos. Una celda OTHER conserva la celda previa de `prev_u`; los
    gatillos analógicos (que q no modela) se copian de `prev_u`."""
    pb = torch.sigmoid(bits_logit.float())
    bits = (torch.rand(pb.shape, generator=gen, device=pb.device) < pb).float()
    st = torch.multinomial(Fn.softmax(st_logit.float(), -1), 1, generator=gen)[:, 0]
    cs = torch.multinomial(Fn.softmax(cs_logit.float(), -1), 1, generator=gen)[:, 0]
    u = prev_u.clone()
    u[:, :8] = bits
    for cls, cells, col in ((st, V.st_cells, 8), (cs, V.cs_cells, 10)):
        cell = cells[cls]
        c0 = cell.clamp_min(0)
        x, y = (c0 // 161 - 80).to(u.dtype), (c0 % 161 - 80).to(u.dtype)
        other = cell < 0
        u[:, col] = torch.where(other, prev_u[:, col], x)
        u[:, col + 1] = torch.where(other, prev_u[:, col + 1], y)
    return u


class QSeqDecoder(nn.Module):
    """q-seq (02 §3.2): cadena autorregresiva del mando del rival u_{f+1..f+L} en LAZO ABIERTO, condicionada solo al
    tronco c_f (historia <= f). Paso k: GRU(du) con h_0 = Linear(c_f) y entrada Linear(ctrl_feat(u_{f+k-1}, vis)).
    En k = 1 la entrada es u^riv_f con visibilidad 1 (I_full) o ceros con visibilidad 0 (I_human); en k >= 2, el
    mando anterior de la cadena (real en teacher forcing, muestreado en `sample`) con visibilidad 1.

    Desviación declarada (Q_ROUTE.md): en k >= 2 los gatillos analógicos de la entrada se ponen a 0, porque q no
    los predice y en muestreo solo podrían copiarse de u_f; así entrenamiento y muestreo ven la misma entrada.
    Salida: mismo códec que q-ctrl (8 bits, stick top-K + OTHER, C-stick top-K + OTHER)."""

    def __init__(self, din, n_st, n_cs, L=19, du=128):
        super().__init__()
        self.L, self.du = int(L), int(du)
        self.sizes = [8, n_st, n_cs]
        self.h0 = nn.Linear(din, du)
        self.inp = nn.Linear(CTRL_DIM, du)
        self.gru = nn.GRU(du, du, batch_first=True)
        self.out = nn.Linear(du, sum(self.sizes))

    def step_input(self, u_prev, vis, first):
        """u_prev [.., 14], vis [..] (0/1) -> rasgo [.., 15]. `first` indica k = 1 (conserva gatillos reales)."""
        u = u_prev * vis[..., None]
        if not first:
            u = torch.cat([u[..., :12], torch.zeros_like(u[..., 12:14])], -1)
        return ctrl_feat(torch.cat([u, vis[..., None]], -1))

    def _inputs(self, u_true, u0, vis0):
        """Entradas de teacher forcing [B, L, 15]: (u_f, u_{f+1}, …, u_{f+L-1})."""
        L = u_true.shape[1]
        first = self.step_input(u0, vis0.to(u0.dtype), True)[:, None]
        if L == 1:
            return first
        rest = self.step_input(u_true[:, :L - 1], torch.ones_like(u_true[:, :L - 1, 0]), False)
        return torch.cat([first, rest], 1)

    def logits(self, c, u_true, u0, vis0):
        """Logits por paso (bits [B,L,8], stick [B,L,n_st], C-stick [B,L,n_cs]). El paso k (0-indexado) solo ve c,
        u0 y u_true[:, :k] (GRU causal): nunca su propio objetivo ni mandos posteriores."""
        o, _ = self.gru(self.inp(self._inputs(u_true, u0, vis0)), self.h0(c)[None].contiguous())
        return torch.split(self.out(o), self.sizes, -1)

    def nll(self, c, u_true, u0, vis0, V) -> torch.Tensor:
        """NLL de cadena por paso en teacher forcing: [B, L] con ℓ_ctrl(k) del mando u_true[:, k]."""
        bits, st, cs = self.logits(c, u_true, u0, vis0)
        return ctrl_step_nll(bits, st, cs, u_true, V)

    @torch.no_grad()
    def sample(self, c, K, gen, u0, vis0, V, L=None) -> torch.Tensor:
        """K cadenas por muestra -> [B·K, L, 14] crudo (las K de cada muestra, contiguas: repeat_interleave)."""
        L = self.L if L is None else int(L)
        assert 1 <= L <= self.L, (L, self.L)
        c = c.repeat_interleave(K, 0)
        prev = (u0 * vis0.to(u0.dtype)[:, None]).repeat_interleave(K, 0)
        vis = vis0.to(u0.dtype).repeat_interleave(K, 0)
        h = self.h0(c)[None].contiguous()
        out = []
        for k in range(L):
            o, h = self.gru(self.inp(self.step_input(prev, vis, k == 0))[:, None], h)
            bits, st, cs = torch.split(self.out(o[:, 0]), self.sizes, -1)
            u = sample_ctrl(bits, st, cs, prev, V, gen)
            out.append(u)
            prev, vis = u, torch.ones_like(vis)
        return torch.stack(out, 1)


class QModel(TaskBase):
    kind = "q"
    slot = 1

    def __init__(self, enc, n_st, n_cs, horizons=(1, 7, 13, 19), hist=16, hid=256, seq_h=0, act_h=(), n_act=None,
                 seq_du=128):
        super().__init__(enc, hist, hid)
        self.horizons = list(horizons)
        self.heads = CtrlHeads(hid, n_st, n_cs, len(self.horizons))

        # entrada residual del mando actual del jugador predicho (preregistro: "u^riv_f entra como entrada residual
        # en I_full para que pueda copiarlo"): logit += a_h·(2b−1) en botones y += a_h·onehot(celda actual).
        self.copy_bits = nn.Parameter(torch.zeros(len(self.horizons)))
        self.copy_st = nn.Parameter(torch.zeros(len(self.horizons)))
        self.copy_cs = nn.Parameter(torch.zeros(len(self.horizons)))
        self.vocab = None          # data.Vocab, lo fija el llamador (necesario para la celda actual)

        # q_route (02 §3.2). Con seq_h = 0 y act_h = () no se crea ningún módulo ni se consume RNG: el modelo es
        # exactamente el de configs/q.json (prueba T1). Se crean DESPUÉS de los módulos existentes, así que su
        # inicialización tampoco altera la de q-ctrl con la misma semilla.
        self.seq_h = int(seq_h or 0)
        self.act_h = [int(h) for h in (act_h or ())]
        self.route = bool(self.seq_h or self.act_h)
        if self.seq_h:
            self.seq = QSeqDecoder(hid, n_st, n_cs, L=self.seq_h, du=seq_du)
        if self.act_h:
            if n_act is None:
                raise ValueError("q-act exige n_act (vocabulario de acciones de train + OTHER)")
            self.n_act = int(n_act)
            self.act_head = nn.Linear(hid, len(self.act_h) * self.n_act)

    def forward(self, win, stage, hide_rival_ctrl=False):
        x, h, z = self.encode(win, stage, hide_rival_ctrl)
        return self._ctrl(self.trunk(x), win, hide_rival_ctrl)

    def forward_route(self, win, stage, hide_rival_ctrl=False):
        """Una pasada del encoder y del tronco -> dict(ctrl=(bits, st, cs) idéntico a forward, c=tronco [B, hid],
        act=logits de q-act [B, len(act_h), n_act] o None)."""
        x, h, z = self.encode(win, stage, hide_rival_ctrl)
        c = self.trunk(x)
        act = self.act_head(c).reshape(len(c), len(self.act_h), self.n_act) if self.act_h else None
        return dict(ctrl=self._ctrl(c, win, hide_rival_ctrl), c=c, act=act)

    def rival_u0(self, win, hide_rival_ctrl=False):
        """Mando del rival en f y su visibilidad: (u0 [B, 14] puesto a 0 si no es visible, vis0 [B])."""
        cur = win[:, -1, self.slot, E.CTRL0:E.CTRL0 + E.N_CTRL]
        vis = hide_slot1(torch.ones_like(win[:, -1, :, :1]), hide_rival_ctrl)[:, self.slot, 0]
        return cur * vis[:, None], vis

    # ---- interfaz con el predictor del presente (02 §4.1). `regime`: 'I_full'/'I_human', bool o tensor [B].
    def _route_inputs(self, win, stage, regime):
        hide = regime_hide(regime)
        win = hide_rival_ctrl_rows(win, hide)
        return win, hide, self.forward_route(win, stage, hide)

    @torch.no_grad()
    def sample_chains(self, win, stage, regime, D, K, gen) -> torch.Tensor:
        """Q-OPEN-SEQ: K cadenas coherentes del mando del rival u_{f+1..f+D+1} -> [B·K, D+1, 14] crudo (ranura 1).
        Solo usa la historia <= f; el predictor directo consume los pasos 1..D (RES-2)."""
        assert self.seq_h, "sample_chains exige q-seq (q_seq_h > 0)"
        win, hide, r = self._route_inputs(win, stage, regime)
        u0, vis0 = self.rival_u0(win, hide)
        return self.seq.sample(r["c"], K, gen, u0, vis0, self.vocab, L=D + 1)

    def chain_logprob(self, win, stage, regime, u_riv_true) -> torch.Tensor:
        """NLL por paso de la cadena real u_riv_true [B, L, 14] bajo q-seq en teacher forcing -> [B, L] (positiva;
        el nombre sigue a 02 §4.1)."""
        assert self.seq_h, "chain_logprob exige q-seq (q_seq_h > 0)"
        win, hide, r = self._route_inputs(win, stage, regime)
        u0, vis0 = self.rival_u0(win, hide)
        return self.seq.nll(r["c"], u_riv_true, u0, vis0, self.vocab)

    def action_probs(self, win, stage, regime, h) -> torch.Tensor:
        """q-act: P(acción del rival en f+h) sobre el vocabulario de train + OTHER -> [B, n_act]."""
        assert self.act_h, "action_probs exige q-act (q_act_h no vacío)"
        _, _, r = self._route_inputs(win, stage, regime)
        return Fn.softmax(r["act"][:, self.act_h.index(int(h))].float(), -1)

    def _ctrl(self, c, win, hide_rival_ctrl):
        bits, st, cs = self.heads(c)
        if self.vocab is not None:
            cur = win[:, -1, self.slot]
            vis = hide_slot1(torch.ones_like(win[:, -1, :, :1]), hide_rival_ctrl)[:, self.slot]   # [B, 1]
            b = (2 * cur[:, E.CTRL0:E.CTRL0 + 8] - 1) * vis
            bits = bits + self.copy_bits[None, :, None] * b[:, None]
            sc = self.vocab.stick(cur[:, E.CTRL0 + 8], cur[:, E.CTRL0 + 9])
            cc = self.vocab.cstick(cur[:, E.CTRL0 + 10], cur[:, E.CTRL0 + 11])
            st = st + self.copy_st[None, :, None] * Fn.one_hot(sc, st.shape[-1]).to(st.dtype)[:, None] * vis[:, None]
            cs = cs + self.copy_cs[None, :, None] * Fn.one_hot(cc, cs.shape[-1]).to(cs.dtype)[:, None] * vis[:, None]
        return bits, st, cs


class BCModel(QModel):
    kind = "bc"
    slot = 0

    def __init__(self, enc, n_st, n_cs, hist=16, hid=256):
        super().__init__(enc, n_st, n_cs, horizons=(1,), hist=hist, hid=hid)


class VHat(TaskBase):
    kind = "vhat"

    def __init__(self, enc, hist=16, hid=512):
        super().__init__(enc, hist, hid)
        self.head = nn.Linear(hid, 1)

    def forward(self, win, stage, hide_rival_ctrl=False):
        x, h, z = self.encode(win, stage, hide_rival_ctrl)
        return self.head(self.trunk(x))[:, 0]


# ---------------------------------------------------------------- W1-L
class W1L(nn.Module):
    kind = "w1l"

    def __init__(self, enc: BlockEncoder, n_act, nb=4, depth=4, heads=8, dim_head=16, mlp_dim=512,
                 proj_hidden=512, dec_hid=512, sigreg_proj=1024, sigreg_knots=17):
        super().__init__()
        self.enc, self.nb, self.k = enc, nb, enc.k
        # Experimental switch: keep the full action-conditioning modules and
        # parameter count, but permit an information ablation at their output.
        self.condition_actions = True
        D = enc.D
        self.n_act = n_act
        self.act_self = LW.Embedder(input_dim=self.k * CTRL_DIM, smoothed_dim=self.k * CTRL_DIM, emb_dim=D)
        self.act_riv = LW.Embedder(input_dim=self.k * CTRL_DIM, smoothed_dim=self.k * CTRL_DIM, emb_dim=D)
        self.role = nn.Parameter(torch.zeros(1, 1, D))
        self.predictor = LW.ARPredictor(num_frames=nb, depth=depth, heads=heads, mlp_dim=mlp_dim,
                                        input_dim=D, hidden_dim=D, output_dim=D, dim_head=dim_head)
        self.pred_proj = LW.MLP(D, proj_hidden, D, norm_fn=nn.BatchNorm1d)
        self.sigreg = LW.SIGReg(knots=sigreg_knots, num_proj=sigreg_proj)
        self.dec_sizes = [n_act] + [k for _, _, k, _ in MODEL_DISC] + [12]
        self.decoder = mlp(D, dec_hid, 2 * sum(self.dec_sizes), depth=2)

    def act_emb(self, acts):
        """acts [B, T, k, 2, 15] (mandos crudos + vis de cada bloque) -> [B, T, D]."""
        B, T = acts.shape[:2]
        a = ctrl_feat(acts)
        s = a[..., 0, :].reshape(B, T, -1)
        r = a[..., 1, :].reshape(B, T, -1)
        return self.act_self(s) + self.act_riv(r) + self.role

    def condition(self, acts):
        """Action context, or an exact-zero control with identical capacity.

        Zeroing after the embedding removes both players' raw controls,
        visibility bits and the learned role token from the predictor while
        retaining every module and parameter in the matched control.
        """
        c = self.act_emb(acts)
        return c if self.condition_actions else c * 0

    def predict(self, z, c):
        """z [B, T, D], c [B, T, D] -> ẑ del bloque siguiente para cada posición (causal)."""
        p = self.predictor(z, c)
        B, T, D = p.shape
        return self.pred_proj(p.reshape(B * T, D)).reshape(B, T, D)

    def decode(self, z):
        """sg(z) [.., D] -> partes [acción, *discretos, cont normalizado] por jugador [.., 2, ...]."""
        out = self.decoder(z.detach()).reshape(*z.shape[:-1], 2, sum(self.dec_sizes))
        return list(torch.split(out, self.dec_sizes, -1))

    def rollout(self, z_hist, tacts, n_future):
        """z_hist [B, nb, D]; tacts [B, >= nb+n_future-1, k, 2, 15], con tacts[:, t] = mandos de la transición desde
        el bloque t (= mandos de las filas del bloque t+1). -> ẑ de los n_future bloques siguientes [B, n_future, D].
        El contexto se trunca a nb bloques, como `JEPA.rollout` de le-wm con history_size."""
        seq = z_hist
        c_all = self.condition(tacts[:, :self.nb + n_future - 1])
        outs = []
        for _ in range(n_future):
            T = seq.shape[1]
            lo = max(0, T - self.nb)
            p = self.predict(seq[:, lo:], c_all[:, lo:T])[:, -1:]
            outs.append(p)
            seq = torch.cat([seq, p], 1)
        return torch.cat(outs, 1)
