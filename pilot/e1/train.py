"""Entrenamiento y evaluación (val) de un brazo de E1. Cada ejecución crea un directorio de run con:
config.json, train_log.jsonl, timing.json, metrics.csv, metrics_per_game.csv, eval_info.json, probe.jsonl (W1-L y
encoders preentrenados) y ckpt.pt (pesos; el directorio de runs está FUERA del repo: $E0_DATA/e1_runs).

Brazos (--arm): w0s | w0s_direct | q | bc | vhat | w1l. Representación (BC/q/V̂ sobre E):
  E-rand  --init-encoder none --freeze-encoder           E0  (por defecto: E aleatorio entrenado con la tarea)
  E0b     --match-flops-of <pretrain> --match-head-flops-of <cabeza congelada correspondiente>
  E1      --init-encoder <run w1l> --freeze-encoder
  E2      --init-encoder <run w1l> --encoder-lr-mult 0.1 E1-S --init-encoder <run w0s> --freeze-encoder
Fracción de datos: --data-frac {0.1,0.3,1.0} (subconjunto determinista por hash del sha1).

NO lee test: no existe --allow-test aquí (solo en final_eval.py).

Ejemplo: python -X utf8 pilot/e1/train.py --arm w0s --cache $E0_DATA/cache/e1_smoke --epochs 1 --seed 0
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

import e1common as E  # noqa: E402
import data as DT  # noqa: E402
import evaluate as EV  # noqa: E402
import models as MD  # noqa: E402
import probes as PR  # noqa: E402

import floors as FL  # noqa: E402

ARMS = ("w0s", "w0s_direct", "q", "bc", "vhat", "w1l")
DEFAULT_OFFSETS = [1, 4, 6, 7, 8, 12, 13, 16, 18, 19, 32]   # preregistro W0-S-anc


def matched_total_steps(base_steps, flops_step, pretraining_flops, head_flops=None, allow_legacy=False):
    """Pasos E0b para igualdad de FLOPs; el modo antiguo queda marcado como no confirmatorio."""
    if not flops_step or not pretraining_flops:
        raise ValueError("E0b exige mediciones no nulas de FLOPs por paso y preentrenamiento")
    if head_flops is None:
        if not allow_legacy:
            raise ValueError("E0b confirmatorio exige medir los FLOPs de la cabeza congelada correspondiente")
        total = base_steps + int(math.ceil(pretraining_flops / flops_step))
        return total, dict(status="legacy_nonconfirmatory", pretraining_flops=pretraining_flops,
                           head_flops=None, target_flops=None, total_steps=total)
    target = pretraining_flops + head_flops
    total = int(math.ceil(target / flops_step))
    return total, dict(status="confirmatory_exact", pretraining_flops=pretraining_flops,
                       head_flops=head_flops, target_flops=target, total_steps=total)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=ARMS, default=None, help="obligatorio (en la línea de comandos o en --config)")
    ap.add_argument("--config", default=None, help="JSON con valores por defecto (los flags explícitos mandan)")
    ap.add_argument("--cache", default=os.path.join(E.CACHE_ROOT, "e1_v1_trval"))
    ap.add_argument("--projectiles", default=None,
                    help="sidecar projectiles.npy [N,4,7] para prereg16; no modifica la caché base")
    ap.add_argument("--name", default=None)
    ap.add_argument("--label", default=None, help="nombre del modelo en las filas de métricas (sin semilla)")
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--regime", choices=["mix", "I_full", "I_human"], default="mix",
                    help="mix = preregistro: un modelo con token de régimen y máscara del rival p = --regime-p")
    ap.add_argument("--regime-p", type=float, default=0.5)
    ap.add_argument("--eval-regimes", default="I_full,I_human")
    ap.add_argument("--max-train-games", type=int, default=0)
    ap.add_argument("--max-val-games", type=int, default=0)
    ap.add_argument("--data-frac", type=float, default=1.0)
    # optimización
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0, help=">0: tope de pasos (manda sobre --epochs)")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--warmup-frac", type=float, default=0.02)
    ap.add_argument("--log-every", type=int, default=100)
    # arquitectura
    ap.add_argument("--hist", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--enc-kind", choices=["prereg", "prereg16", "tx", "mlp"], default="prereg")
    ap.add_argument("--enc-depth", type=int, default=2)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--hid", type=int, default=0, help="0 = 512 en W0-S/directo, 256 en q/BC/V̂ (cabeza 2×256)")
    ap.add_argument("--act-emb", type=int, default=32)
    ap.add_argument("--cont-head", choices=["twohot", "huber"], default="twohot")
    ap.add_argument("--n-bins", type=int, default=41)
    # q_route (02 §3.2–§3.3): con los valores por defecto no se crea nada y q es exactamente configs/q.json
    ap.add_argument("--q-seq-h", type=int, default=0, help="q-seq: longitud L de la cadena del rival (0 = sin q-seq)")
    ap.add_argument("--q-act-h", default="", help="q-act: horizontes de la acción del rival, p. ej. 7,13,19")
    ap.add_argument("--q-seq-w", type=float, default=1.0, help="λ_seq (02 §3.3; se sella, no se barre)")
    ap.add_argument("--q-act-w", type=float, default=1.0, help="λ_act (02 §3.3; se sella, no se barre)")
    ap.add_argument("--q-seq-du", type=int, default=128, help="anchura de la GRU de q-seq")
    ap.add_argument("--val-subset", choices=["all", "A"], default="all",
                    help="A = la pérdida de selección de checkpoint usa solo V_a (bucket val < 0,6515; 02 §6.0)")
    # W0-S / directo
    ap.add_argument("--w-change", type=float, default=3.0)
    ap.add_argument("--rollout-steps", type=int, default=8, help="W0-S: pasos de despliegue en la pérdida (DESIGN: 8)")
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--ss-max", type=float, default=0.5, help="prob. máx. de realimentar discretos predichos")
    ap.add_argument("--riv-unk-p", type=float, default=0.25, help="UNK del rival en mandos futuros (diagnóstico O1)")
    ap.add_argument("--offsets", default=",".join(map(str, DEFAULT_OFFSETS)))
    # W1-L
    ap.add_argument("--sigreg-lambda", type=float, default=0.09)
    ap.add_argument("--sigreg-proj", type=int, default=1024)
    ap.add_argument("--ar-blocks", type=int, default=2, help="W1-L: bloques extra de despliegue AR en la pérdida")
    ap.add_argument("--pred-depth", type=int, default=4)
    ap.add_argument("--dec-hid", type=int, default=256, help="decodificador de campos de W1-L (paridad ±10 %% con W0-S)")
    ap.add_argument("--w1l-no-actions", action="store_true",
                    help="control W1-L: anula el condicionamiento de acciones tras su embedding; conserva capacidad")
    ap.add_argument("--sadl", action="store_true", help="SADL (Algoritmo 1 de 2611.21596v1; desactivado por defecto)")
    ap.add_argument("--sadl-lambda", type=float, default=0.01)
    ap.add_argument("--sadl-alpha", type=float, default=0.5)
    ap.add_argument("--sadl-gamma", type=float, default=9.0)
    ap.add_argument("--sadl-rho", type=float, default=1e-3)
    ap.add_argument("--sadl-eps", type=float, default=1e-6)
    ap.add_argument("--probe-n", type=int, default=4096)
    # representación
    ap.add_argument("--init-encoder", default="none", help="none | ruta a un run (usa su ckpt.pt, prefijo enc.)")
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--encoder-lr-mult", type=float, default=1.0)
    ap.add_argument("--match-flops-of", default=None, help="E0b: run de preentrenamiento cuya medición se iguala")
    ap.add_argument("--match-head-flops-of", default=None,
                    help="E0b confirmatorio: run de la cabeza congelada correspondiente; exige timing.json")
    ap.add_argument("--allow-legacy-e0b-match", action="store_true",
                    help="compatibilidad explícita: fórmula antigua sin cabeza medida; NO confirmatoria")
    ap.add_argument("--extra-steps", type=int, default=0)
    # evaluación
    ap.add_argument("--eval-batch", type=int, default=4096)
    ap.add_argument("--val-every-frac", type=float, default=0.1,
                    help="pérdida en val cada fracción de pasos; se guarda el checkpoint con menor pérdida en val")
    ap.add_argument("--val-batches", type=int, default=16)
    ap.add_argument("--eval-variants", default="oracle_u,persist_u,shuffled_u,unk_opp,present_persist,present_q")
    ap.add_argument("--q-run", default=None,
                    help="run de q para present_q (W0-S, bucle cerrado) o present_qseq/present_qhold (directo)")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--anchor-stride", type=int, default=4,
                    help="paso entre anclas de evaluación (preregistro: 4; registrado)")
    ap.add_argument("--no-eval", action="store_true")
    # sistema
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data-device", default="auto")
    ap.add_argument("--data-vram-reserve-gb", type=float, default=8.0,
                    help="margen exigido para modelo/optimizador/activaciones si --data-device cuda")
    ap.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--attn", choices=["math", "flash", "efficient", "cudnn", "auto"], default="math")
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    return ap


def parse_args(argv=None):
    ap = build_parser()
    a0, _ = ap.parse_known_args(argv)
    if a0.config:
        with open(a0.config, encoding="utf-8") as fh:
            cfg = json.load(fh)
        ap.set_defaults(**{k.replace("-", "_"): v for k, v in cfg.items() if not k.startswith("_")})
    a = ap.parse_args(argv)
    if a.arm is None:
        ap.error("falta --arm")
    a.eval_variants = [v for v in a.eval_variants.split(",") if v]
    a.offsets = [int(x) for x in str(a.offsets).split(",")] if isinstance(a.offsets, str) else list(a.offsets)
    a.eval_regimes = [r for r in str(a.eval_regimes).split(",") if r]
    if not a.hid:
        a.hid = 512 if a.arm in ("w0s", "w0s_direct") else 256
    a.q_act_h = parse_hs(a.q_act_h)
    if (a.q_seq_h or a.q_act_h) and a.arm != "q":
        ap.error("--q-seq-h/--q-act-h solo valen para --arm q")
    if a.w1l_no_actions and a.arm != "w1l":
        ap.error("--w1l-no-actions solo vale para --arm w1l")
    return a


def parse_hs(x) -> list[int]:
    """'7,13,19' | [7, 13, 19] | '' | None -> lista de enteros."""
    if x is None or x == "":
        return []
    if isinstance(x, str):
        return [int(t) for t in x.split(",") if t.strip()]
    return [int(t) for t in x]


def selection_anchors(blk_va, anchors, subset: str):
    """Anclas de la pérdida de selección de checkpoint. 'all' = comportamiento sellado (todo val); 'A' = solo V_a
    (02 §6.0, prueba T12): ninguna fila de V_b entra en la selección."""
    if subset == "all":
        return anchors
    if subset != "A":
        raise ValueError(subset)
    keep_a = {g["sha1"] for g in blk_va.games if E.val_half(g["sha1"]) == "A"}
    return DT.anchors_in_games(blk_va, anchors, keep_a)


def q_route_active(args) -> bool:
    return args.arm == "q" and bool(getattr(args, "q_seq_h", 0) or parse_hs(getattr(args, "q_act_h", None)))


# ---------------------------------------------------------------- utilidades de sistema
def sdpa_ctx(attn: str):
    if attn == "auto":
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    m = dict(math=SDPBackend.MATH, flash=SDPBackend.FLASH_ATTENTION, efficient=SDPBackend.EFFICIENT_ATTENTION,
             cudnn=SDPBackend.CUDNN_ATTENTION)
    return sdpa_kernel([m[attn]])


def autocast(args):
    if args.precision == "bf16":
        return torch.autocast(device_type="cuda" if args.device.startswith("cuda") else "cpu", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def sync(args):
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()


def data_placement(requested, nbytes, device, free_bytes=None, reserve_gb=8.0):
    """Decide/valida residencia del Block sin cambiar todavía el default ``auto`` no calibrado."""
    legacy_auto_limit = 3_000_000_000
    if requested == "auto":
        chosen = device if nbytes < legacy_auto_limit else "cpu"
        return chosen, dict(requested=requested, chosen=chosen, block_bytes=int(nbytes),
                            policy="legacy_auto_3GB_pending_benchmark")
    if requested.startswith("cuda"):
        if not device.startswith("cuda") or not torch.cuda.is_available():
            raise ValueError("--data-device cuda exige entrenamiento CUDA disponible")
        free = int(torch.cuda.mem_get_info(device)[0] if free_bytes is None else free_bytes)
        reserve = int(reserve_gb * 2**30)
        if nbytes + reserve > free:
            raise MemoryError(f"Block+reserva no caben en VRAM: {nbytes / 2**30:.2f} + "
                              f"{reserve / 2**30:.2f} GiB > {free / 2**30:.2f} GiB libres")
        return requested, dict(requested=requested, chosen=requested, block_bytes=int(nbytes),
                               free_bytes_preflight=free, reserve_bytes=reserve,
                               policy="explicit_cuda_preflight")
    return requested, dict(requested=requested, chosen=requested, block_bytes=int(nbytes), policy="explicit")


def ckpt_path(run):
    return os.path.join(run, "ckpt.pt")


# ---------------------------------------------------------------- construcción
def stats(blk_tr: DT.Block, offsets, seed, n=200_000):
    """Estadísticas en CPU para que la residencia CPU/CUDA no cambie reducciones ni normalización."""
    R = blk_tr.R
    anc = blk_tr.train_anchors(1, max(offsets) + 1)
    rng = np.random.default_rng(seed)
    a = torch.as_tensor(rng.choice(anc, min(n, len(anc)), replace=False), device=R.device)
    # La indexación puede ocurrir donde resida el Block, pero todos los cálculos se hacen sobre los mismos
    # float32 en CPU. Esto evita diferencias de orden de reducción al activar --data-device cuda.
    x0 = R[a][..., :12].cpu()
    mu = x0.mean((0, 1))
    sd = x0.std((0, 1)).clamp_min(1e-3)
    dsd = (R[a + 1][..., :12].cpu() - x0).std((0, 1)).clamp_min(1e-3)
    dsd_h = torch.stack([(R[a + h][..., :12].cpu() - x0).std((0, 1)).clamp_min(1e-3) for h in offsets])
    return mu, sd, dsd, dsd_h


def build_model(args, V: DT.Vocab, mu, sd, dsd, dsd_h):
    feat = MD.Feat(V.n_act, V.a_lut.cpu(), mu, sd, emb=args.act_emb)
    if args.enc_kind == "prereg16":
        enc = MD.Prereg16Encoder(feat, hist=args.hist, d=args.d, D=args.D, depth=args.enc_depth)
    else:
        enc = MD.BlockEncoder(feat, k=args.k, d=args.d, D=args.D, kind=args.enc_kind, depth=args.enc_depth)
    if args.arm == "w0s":
        m = MD.W0S(enc, V.n_act, dsd, hist=args.hist, hid=args.hid, cont_head=args.cont_head, n_bins=args.n_bins)
    elif args.arm == "w0s_direct":
        m = MD.W0SDirect(enc, V.n_act, dsd_h, args.offsets, hist=args.hist, hid=args.hid, cont_head=args.cont_head,
                         n_bins=args.n_bins)
    elif args.arm == "q":
        # getattr: los config.json de runs anteriores a q_route no tienen estas claves (= q.json)
        m = MD.QModel(enc, V.n_st, V.n_cs, horizons=E.H_Q, hist=args.hist, hid=args.hid,
                      seq_h=getattr(args, "q_seq_h", 0) or 0, act_h=parse_hs(getattr(args, "q_act_h", None)),
                      n_act=V.n_act, seq_du=getattr(args, "q_seq_du", 128) or 128)
    elif args.arm == "bc":
        m = MD.BCModel(enc, V.n_st, V.n_cs, hist=args.hist, hid=args.hid)
    elif args.arm == "vhat":
        m = MD.VHat(enc, hist=args.hist, hid=args.hid)
    else:
        m = MD.W1L(enc, V.n_act, nb=args.hist // args.k, depth=args.pred_depth, sigreg_proj=args.sigreg_proj,
                   dec_hid=getattr(args, "dec_hid", 256))
        m.condition_actions = not getattr(args, "w1l_no_actions", False)
    return m


def load_encoder(model, run, freeze):
    sd = torch.load(ckpt_path(run), map_location="cpu", weights_only=False)["model"]
    enc_sd = {k[4:]: v for k, v in sd.items() if k.startswith("enc.")}
    missing, unexpected = model.enc.load_state_dict(enc_sd, strict=True), None
    if freeze:
        for p in model.enc.parameters():
            p.requires_grad_(False)
        model.freeze_encoder = True
    return dict(init_encoder=run, n_tensors=len(enc_sd), freeze=freeze, load=str(missing))


# ---------------------------------------------------------------- pasos de entrenamiento por brazo
class Stepper:
    def __init__(self, args, model, blk, V, returns=None):
        self.a, self.m, self.blk, self.V = args, model, blk, V
        self.returns = returns
        self.gen = torch.Generator(device=args.device).manual_seed(args.seed + 17)
        a = args
        if a.arm == "w0s":
            self.after = max(1, a.rollout_steps)
        elif a.arm == "w0s_direct":
            self.after = max(a.offsets)
        elif a.arm == "q":
            self.after = max(E.H_Q + [getattr(a, "q_seq_h", 0) or 0] + parse_hs(getattr(a, "q_act_h", None)))
        elif a.arm == "bc":
            self.after = 1
        elif a.arm == "vhat":
            self.after = 0
        else:
            self.after = a.k * (1 + a.ar_blocks)
        self.anchors = blk.train_anchors(a.hist, self.after + 1)
        self.progress = 0.0

    def batch(self, idx_np):
        a = self.a
        idx = torch.as_tensor(idx_np, device=self.blk.R.device)
        rows = DT.gather(self.blk.R, idx, -(a.hist - 1), 1 + self.after)
        sp = torch.randint(0, 2, (len(idx),), generator=self.gen, device=a.device)
        rows = DT.persp(rows.to(a.device, non_blocking=True), sp)
        return idx, rows, sp, self.blk.stage[idx].to(a.device)

    def _unk(self, u):
        """UNK del rival (ranura 1) con prob. riv_unk_p por muestra: mando a 0 y visibilidad 0."""
        if self.a.riv_unk_p <= 0:
            return u
        m = (torch.rand(len(u), generator=self.gen, device=u.device) < self.a.riv_unk_p)
        u = u.clone()
        u[m, ..., 1, :] = 0
        return u

    def regime_mask(self, B, device):
        """Régimen por muestra. 'mix' (preregistro): máscara del mando del rival con p = regime_p por muestra; la
        visibilidad (0/1) del mando del rival hace de token de régimen. Devuelve bool o tensor bool [B]."""
        if self.a.regime == "mix":
            return torch.rand(B, generator=self.gen, device=device) < self.a.regime_p
        return self.a.regime == "I_human"

    def __call__(self, idx_np):
        a, m = self.a, self.m
        idx, rows, sp, stage = self.batch(idx_np)
        H = a.hist
        logs = {}
        hide = self.regime_mask(len(idx), rows.device)
        if a.arm == "w0s":
            R_ = max(1, a.rollout_steps)
            win = DT.hide_rival_rows(rows[:, :H], hide)
            ss = a.ss_max * min(1.0, self.progress * 2)            # scheduled sampling con rampa en la 1ª mitad
            tot, wsum = 0.0, 0.0
            for t in range(R_):
                nxt = rows[:, H + t]
                prev = win[:, -1]
                u = self._unk(MD.ctrl_raw_vis(nxt))
                parts = m(win, u, stage, hide)
                ev = DT.event_labels(prev, nxt)
                l, d = m.heads.loss(parts, prev, nxt, ev, m.dsd, self.V, a.w_change)
                tot, wsum = tot + a.rho ** t * l, wsum + a.rho ** t
                if t == 0:
                    logs.update(d)
                if t < R_ - 1:
                    new = m.heads.next_raw(prev, parts, nxt[..., E.CTRL0:E.CTRL0 + E.N_CTRL], self.V, m.dsd)
                    keep_pred = (torch.rand(len(new), generator=self.gen, device=new.device) < ss)
                    disc_cols = [E.I_ACT] + [c for _, c, _, _ in MD.MODEL_DISC]
                    true_next = nxt.clone()
                    mix = new.clone()
                    mix[:, :, disc_cols] = torch.where(keep_pred[:, None, None], new[:, :, disc_cols],
                                                       true_next[:, :, disc_cols])
                    mix = DT.hide_rival_rows(mix, hide)
                    win = torch.cat([win[:, 1:], mix[:, None]], 1)
            loss = tot / wsum
        elif a.arm == "w0s_direct":
            win = DT.hide_rival_rows(rows[:, :H], hide)
            u_seq = self._unk(MD.ctrl_raw_vis(rows[:, H:H + m.h_max]))
            parts = m(win, u_seq, stage, hide)
            prev = win[:, -1:].expand(-1, len(m.offsets), -1, -1)
            tgt = torch.stack([rows[:, H - 1 + h] for h in m.offsets], 1)
            ev = torch.stack([DT.event_labels_window(rows, H - 1, h) for h in m.offsets], 1)
            loss, logs = m.heads.loss(parts, prev, tgt, ev, m.dsd_h[None, :, None, :], self.V, a.w_change)
        elif a.arm in ("q", "bc"):
            win = DT.hide_rival_rows(rows[:, :H], hide)
            route = m.forward_route(win, stage, hide) if getattr(m, "route", False) else None
            outs = route["ctrl"] if route is not None else m(win, stage, hide)
            loss = 0.0
            for hi, h in enumerate(m.horizons):
                bits, st, cs = DT.q_targets(rows[:, H - 1 + h], self.V, m.slot)
                loss = loss + MD.CtrlHeads.loss(outs, hi, bits, st, cs)
            if route is not None:
                loss = loss + self.q_route_loss(m, route, rows, win, hide, logs)
        elif a.arm == "vhat":
            win = DT.hide_rival_rows(rows[:, :H], hide)
            G = self.returns[idx].to(a.device) * (1 - 2 * sp.float())
            loss = Fn.mse_loss(m(win, stage, hide).float(), G)
        else:
            loss, logs = self.w1l(rows, stage, hide)
        logs["loss"] = loss.detach()
        return loss, logs

    def q_route_loss(self, m, route, rows, win, hide, logs):
        """λ_seq·(1/L)·Σ_k ℓ_ctrl^seq(k) + λ_act·Σ_h CE(q-act_h, a^riv_{f+h}) (02 §3.3). rows en perspectiva: la
        fila H-1 es f; el objetivo de q-seq son las filas H..H+L-1 (f+1..f+L) de la ranura 1, en teacher forcing
        con los mandos reales del rival; el de q-act, la acción de la ranura 1 en la fila H-1+h."""
        a, H = self.a, self.a.hist
        extra = 0.0
        if m.seq_h:
            u_true = rows[:, H:H + m.seq_h, 1, E.CTRL0:E.CTRL0 + E.N_CTRL]
            u0, vis0 = m.rival_u0(win, hide)
            l_seq = m.seq.nll(route["c"], u_true, u0, vis0, self.V).mean()
            extra = extra + a.q_seq_w * l_seq
            logs["l_seq"] = l_seq.detach()
        if m.act_h:
            l_act = 0.0
            for j, h in enumerate(m.act_h):
                y = DT.q_act_target(rows[:, H - 1 + h], self.V, 1)
                l_act = l_act + Fn.cross_entropy(route["act"][:, j].float(), y)
            extra = extra + a.q_act_w * l_act
            logs["l_act"] = l_act.detach()
        return extra

    def w1l(self, rows, stage, hide):
        a, m = self.a, self.m
        k, nb = a.k, a.hist // a.k
        T = nb + 1 + a.ar_blocks
        B = len(rows)
        blocks = rows[:, :T * k].reshape(B, T, k, 2, -1)
        acts = MD.ctrl_raw_vis(blocks)                                   # [B, T, k, 2, 15]
        tacts = acts[:, 1:].clone()                                      # transición desde el bloque t
        tacts[:, :nb - 1] = MD.hide_slot1(tacts[:, :nb - 1], hide)        # mandos pasados del rival (régimen)
        if a.riv_unk_p > 0:
            mk = torch.rand(B, generator=self.gen, device=rows.device) < a.riv_unk_p
            tacts[mk, nb - 1:, :, 1, :] = 0
        h, z = m.enc(blocks, stage)                                      # [B, T, d], [B, T, D]
        c = m.condition(tacts)                                           # [B, T-1, D]
        pred = m.predict(z[:, :nb], c[:, :nb])
        pred_loss = (pred.float() - z[:, 1:nb + 1].float()).pow(2).mean()
        ar_loss = torch.zeros((), device=rows.device)
        if a.ar_blocks > 0:
            zf = m.rollout(z[:, :nb], tacts, 1 + a.ar_blocks)
            ar_loss = (zf[:, 1:].float() - z[:, nb + 1:].float()).pow(2).mean()
        endpoint = z.float().transpose(0, 1)
        sig = m.sigreg(endpoint)
        loss = pred_loss + ar_loss + a.sigreg_lambda * sig
        logs = dict(pred_loss=pred_loss.detach(), ar_loss=ar_loss.detach(), sigreg=sig.detach())
        if getattr(self, "sadl", None) is not None:
            self.sadl.calibrate(m.sigreg, endpoint)
            s, d = self.sadl(h.reshape(-1, h.shape[-1]), z.reshape(-1, z.shape[-1]), sig)
            loss = loss + s
            logs.update(d)
        # decodificador de campos sobre sg(z) (solo medida)
        parts = m.decode(z)
        last = blocks[:, :, -1]                                          # [B, T, 2, NC]
        ya = self.V.act(last[..., E.I_ACT]).clamp(max=m.n_act - 1)
        dl = Fn.cross_entropy(parts[0].float().reshape(-1, m.n_act), ya.reshape(-1))
        for (name, col, kk, off), o in zip(MD.MODEL_DISC, parts[1:-1]):
            y = (last[..., col].long() + off).clamp(0, kk - 1)
            dl = dl + Fn.cross_entropy(o.float().reshape(-1, kk), y.reshape(-1))
        mu, sd = m.enc.feat.mu, m.enc.feat.sd
        dl = dl + Fn.huber_loss(parts[-1].float(), (last[..., :12] - mu) / sd)
        logs["dec_loss"] = dl.detach()
        return loss + dl, logs


def measure_flops(step, idx_np):
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            loss, _ = step(idx_np)
            loss.backward()
        step.m.zero_grad(set_to_none=True)
        return int(fc.get_total_flops())
    except Exception as e:  # noqa: BLE001
        print(f"aviso: FlopCounterMode falló ({e})", flush=True)
        return None


@torch.no_grad()
def probe_encoder(model, blk_va, args, max_n):
    """Sonda de colapso sobre una muestra fija de val (mismas anclas en cada evaluación)."""
    model.eval()
    anchors = PR.validation_probe_anchors(blk_va.games, args.hist, max_n)
    sel = torch.as_tensor(anchors, device=blk_va.R.device)
    Hs, Zs = [], []
    for c0 in range(0, len(sel), 2048):
        idx = sel[c0:c0 + 2048]
        win = DT.gather(blk_va.R, idx, -(args.hist - 1), 1).to(args.device)
        blocks = MD.to_blocks(win, args.k)
        enc_blocks = blocks if args.enc_kind == "prereg16" else blocks[:, -1:]
        h, z = model.enc(enc_blocks, blk_va.stage[idx].to(args.device))
        Hs.append(h[:, 0].float())
        Zs.append(z[:, 0].float())
    model.train()
    if getattr(model, "freeze_encoder", False):
        model.enc.eval()
    return dict(H=PR.collapse_probe(torch.cat(Hs)), Z=PR.collapse_probe(torch.cat(Zs)))


# ---------------------------------------------------------------- principal
def main(argv=None):
    args = parse_args(argv)
    E.assert_test_unopened()
    t_all = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32
    E.set_anchor_stride(args.anchor_stride)
    name = args.name or f"{args.arm}_{args.regime}_s{args.seed}"
    run = E.make_run_dir(name, args.runs_root)
    print(f"run: {run}", flush=True)
    log_fh = open(os.path.join(run, "train_log.jsonl"), "w", encoding="utf-8")

    # ---- datos (solo train/val; la guarda anti-test está en load_cache)
    t0 = time.perf_counter()
    arrs, games = DT.load_cache(args.cache, allow_test=False, context="train.py",
                                max_games=dict(train=args.max_train_games, val=args.max_val_games),
                                projectiles_path=args.projectiles)
    if args.enc_kind == "prereg16" and "projectiles" not in arrs:
        raise ValueError("prereg16 exige --projectiles PATH (sidecar [N,4,7])")
    tr = DT.subset_train(games, args.data_frac)
    va = [g for g in games if g["split"] == "val"]
    voc = json.load(open(os.path.join(args.cache, "vocab.json"), encoding="utf-8"))
    row_width = E.NC_WITH_ITEMS if "projectiles" in arrs else E.NC
    nbytes = sum(g["n"] for g in tr + va) * 2 * row_width * np.dtype(np.float32).itemsize
    ddev, placement = data_placement(args.data_device, nbytes, args.device,
                                     reserve_gb=args.data_vram_reserve_gb)
    blk_tr = DT.Block(arrs, tr, device=ddev)
    blk_va = DT.Block(arrs, va, device=ddev, keep_view=True)
    commit = None
    if args.arm in ("w0s", "w0s_direct", "w1l") and not args.no_eval:   # desglose comprometido / de decisión
        cf = ("action", "action_frame", "airborne", "hitlag_left", "hitstun_left")
        commit = EV.CommitTable([{k_: arrs[k_][g["start"]:g["start"] + g["n"]] for k_ in cf} for g in tr], E.H_DYN)
    elif q_route_active(args) and args.q_act_h and not args.no_eval:
        # q_route: tabla mecánica POR PUERTO como RELIABILITY (02 §5), ajustada solo en train, con conteos para p_T
        cf = ("action", "action_frame", "airborne", "hitlag_left", "hitstun_left")
        commit = EV.CommitTable([{k_: arrs[k_][g["start"]:g["start"] + g["n"]] for k_ in cf} for g in tr],
                                args.q_act_h, per_port=True, actions=voc["actions"])
    del arrs
    V = DT.Vocab(voc, device=args.device)
    t_load = time.perf_counter() - t0
    mu, sd, dsd, dsd_h = stats(blk_tr, args.offsets, args.seed)
    model = build_model(args, V, mu, sd, dsd, dsd_h)
    enc_info = None
    if args.init_encoder != "none":
        enc_info = load_encoder(model, args.init_encoder, args.freeze_encoder)
    elif args.freeze_encoder:          # E-rand: encoder aleatorio congelado
        for p in model.enc.parameters():
            p.requires_grad_(False)
        model.freeze_encoder = True
    if hasattr(model, "copy_bits"):
        model.vocab = V                 # entrada residual del mando actual (q / BC)
    model.to(args.device)
    returns = DT.returns_tensor(blk_tr) if args.arm == "vhat" else None
    step = Stepper(args, model, blk_tr, V, returns)
    val_step = Stepper(args, model, blk_va, V, DT.returns_tensor(blk_va) if args.arm == "vhat" else None)
    val_step.gen.manual_seed(999)
    val_step.anchors = selection_anchors(blk_va, val_step.anchors, args.val_subset)
    vrng = np.random.default_rng(999)
    val_idx = [vrng.choice(val_step.anchors, args.batch) for _ in range(args.val_batches)] if len(val_step.anchors) else []
    if args.arm == "w1l" and args.sadl:
        step.sadl = PR.SADL(lam=args.sadl_lambda, alpha=args.sadl_alpha, gamma=args.sadl_gamma,
                            rho=args.sadl_rho, eps=args.sadl_eps).to(args.device)
    enc_params = [p for p in model.enc.parameters() if p.requires_grad]
    other = [p for n_, p in model.named_parameters() if p.requires_grad and not n_.startswith("enc.")]
    groups = [dict(params=other, lr=args.lr)]
    if enc_params:
        groups.append(dict(params=enc_params, lr=args.lr * args.encoder_lr_mult))
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)

    rng = np.random.default_rng(args.seed)
    steps_per_epoch = max(1, len(step.anchors) // args.batch)
    total = args.max_steps or max(1, int(round(args.epochs * steps_per_epoch)))
    with sdpa_ctx(args.attn), autocast(args):
        flops_step = measure_flops(step, rng.choice(step.anchors, args.batch))
    match = None
    if args.match_flops_of:
        ref = json.load(open(os.path.join(args.match_flops_of, "timing.json"), encoding="utf-8"))
        head = (json.load(open(os.path.join(args.match_head_flops_of, "timing.json"), encoding="utf-8"))
                if args.match_head_flops_of else {})
        total, match = matched_total_steps(total, flops_step, ref.get("train_flops_total"),
                                           head.get("train_flops_total"), args.allow_legacy_e0b_match)
        match.update(pretraining_run=args.match_flops_of, head_run=args.match_head_flops_of,
                     flops_per_step=flops_step)
    if args.extra_steps:
        total += args.extra_steps
        if match:
            match.update(status="nonconfirmatory_extra_steps", explicit_extra_steps=args.extra_steps,
                         total_steps=total)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=total,
                                                pct_start=args.warmup_frac)
    n_par = MD.n_params(model)
    config = dict(vars(args), run_dir=run, protocol=E.PROTOCOL, anchor_stride=args.anchor_stride, n_params=n_par,
                  n_params_trainable=MD.n_params(model, True), n_params_encoder=MD.n_params(model.enc),
                  train_games=[g["sha1"] for g in tr], val_games=[g["sha1"] for g in va], n_train_frames=len(blk_tr),
                  n_val_frames=len(blk_va), n_train_anchors=int(len(step.anchors)), data_device=ddev,
                  data_placement=placement,
                  steps_per_epoch=steps_per_epoch, total_steps=total, flops_per_step=flops_step, encoder=enc_info,
                  match_flops=match, env=E.env_info(torch),
                  simplifications=(["proyectiles solo en observaciones del encoder; W0-S-AR pone a cero sus slots "
                                     "al realimentar filas predichas"] if args.enc_kind == "prereg16" else
                                    ["sin proyectiles ni Randall (no están en la caché)"]) + ["sin espejo",
                                   "contadores como Δ continuos (sin cabeza de modo)", "sin ensamble de 5",
                                   "W1-L sin cabezas r/V/eventos (solo decodificador de campos sobre sg(z))"],
                  lewm_commit=MD.LW.LEWM_COMMIT)
    if q_route_active(args):
        config["q_route"] = dict(
            spec="ruta_sota/02_MODELO_DEL_RIVAL_Q.md §3.2-§3.3; pilot/e1/Q_ROUTE.md",
            q_seq_h=args.q_seq_h, q_act_h=args.q_act_h, q_seq_w=args.q_seq_w, q_act_w=args.q_act_w,
            q_seq_du=args.q_seq_du, val_subset=args.val_subset,
            n_params_seq=MD.n_params(model.seq) if model.seq_h else 0,
            n_params_act=MD.n_params(model.act_head) if model.act_h else 0,
            deviations=["q-ctrl comparte tronco con q-seq/q-act: no es el q-ctrl de configs/q.json",
                        "q-seq: gatillos analógicos a 0 en la entrada de los pasos k >= 2",
                        "pérdida de selección = pérdida total (q-ctrl + λ_seq·q-seq + λ_act·q-act)"])
    E.dump_json(os.path.join(run, "config.json"), config)
    print(f"{args.arm}: {n_par} parámetros ({config['n_params_trainable']} entrenables); train {len(tr)} partidas "
          f"({len(blk_tr)} frames), val {len(va)}; {total} pasos; carga {t_load:.1f}s", flush=True)

    # ---- entrenamiento
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    model.train()
    if getattr(model, "freeze_encoder", False):
        model.enc.eval()
    probes = []
    if args.arm == "w1l" or args.init_encoder != "none":
        with sdpa_ctx(args.attn), autocast(args):
            probes.append(dict(step=0, **probe_encoder(model, blk_va, args, args.probe_n)))
    step_times = []
    val_every = max(1, int(round(args.val_every_frac * total))) if args.val_every_frac > 0 else 0
    best = dict(val_loss=float("inf"), step=None, state=None)
    val_hist = []

    @torch.no_grad()
    def val_loss():
        """Pérdida de entrenamiento en un subconjunto fijo de val (selección de checkpoint del preregistro)."""
        if not val_idx:
            return float("nan")
        model.eval()
        val_step.gen.manual_seed(999)
        tot = sum(float(val_step(ix)[0]) for ix in val_idx) / len(val_idx)
        model.train()
        if getattr(model, "freeze_encoder", False):
            model.enc.eval()
        return tot

    t_train0 = time.perf_counter()
    perm, pos, done = rng.permutation(step.anchors), 0, 0
    t_int = time.perf_counter()
    agg = {}
    with sdpa_ctx(args.attn), autocast(args):
        while done < total:
            if pos + args.batch > len(perm):
                perm, pos = rng.permutation(step.anchors), 0
            timed = 10 <= done < 110
            if timed:
                sync(args)
                ts = time.perf_counter()
            step.progress = done / total
            loss, logs = step(perm[pos:pos + args.batch])
            pos += args.batch
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], args.clip)
            opt.step()
            sched.step()
            done += 1
            if timed:
                sync(args)
                step_times.append(time.perf_counter() - ts)
            for k_, v_ in logs.items():
                agg[k_] = agg.get(k_, 0.0) + (v_ if torch.is_tensor(v_) else torch.tensor(v_))
            if done % args.log_every == 0 or done == total:
                sync(args)
                dt = time.perf_counter() - t_int
                n_int = args.log_every if done % args.log_every == 0 else done % args.log_every
                rec = dict(step=done, **{k_: float(v_) / n_int for k_, v_ in agg.items()}, grad_norm=float(gn),
                           lr=sched.get_last_lr()[0], samples_per_s=n_int * args.batch / dt,
                           elapsed_s=time.perf_counter() - t_train0)
                if args.device.startswith("cuda"):
                    rec["vram_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
                log_fh.write(json.dumps(rec) + "\n")
                log_fh.flush()
                print(json.dumps({k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in rec.items()}),
                      flush=True)
                agg, t_int = {}, time.perf_counter()
                if not math.isfinite(rec["loss"]):
                    raise FloatingPointError("pérdida no finita")
            if val_every and (done % val_every == 0 or done == total):
                vl = val_loss()
                val_hist.append(dict(step=done, val_loss=vl))
                log_fh.write(json.dumps(dict(step=done, val_loss=vl)) + "\n")
                if vl < best["val_loss"]:
                    best = dict(val_loss=vl, step=done,
                                state={k_: v_.detach().to("cpu", copy=True) for k_, v_ in model.state_dict().items()})
    sync(args)
    t_train = time.perf_counter() - t_train0
    torch.save(dict(model=model.state_dict(), config=config, step=done), os.path.join(run, "ckpt_last.pt"))
    if best["state"] is not None:                      # checkpoint con menor pérdida en val (preregistro)
        model.load_state_dict(best["state"])
    torch.save(dict(model=model.state_dict(), config=config, step=best["step"] or done,
                    val_loss=best["val_loss"]), ckpt_path(run))
    if args.arm == "w1l" or args.init_encoder != "none":
        with sdpa_ctx(args.attn), autocast(args):
            probes.append(dict(step=done, **probe_encoder(model, blk_va, args, args.probe_n)))
    if probes:
        with open(os.path.join(run, "probe.jsonl"), "w", encoding="utf-8") as fh:
            for p in probes:
                fh.write(json.dumps(p) + "\n")
    timing = dict(selected_step=best["step"], selected_val_loss=best["val_loss"], val_history=val_hist,
                  load_seconds=t_load, train_seconds=t_train, steps=done, batch=args.batch,
                  step_ms_p50=float(np.median(step_times) * 1e3) if step_times else None,
                  step_ms_p90=float(np.percentile(step_times, 90) * 1e3) if step_times else None,
                  step_ms_mean_overall=t_train / max(done, 1) * 1e3,
                  samples_per_s_overall=done * args.batch / t_train, flops_per_step=flops_step,
                  train_flops_total=(flops_step * done) if flops_step else None,
                  vram_peak_alloc_mb=(torch.cuda.max_memory_allocated() / 2**20) if args.device.startswith("cuda")
                  else None,
                  vram_peak_reserved_mb=(torch.cuda.max_memory_reserved() / 2**20) if args.device.startswith("cuda")
                  else None,
                  peak_rss_mb=E.peak_rss_mb())

    # ---- evaluación en val (mismas métricas que E0)
    ev = {}
    if not args.no_eval:
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        rec = EV.Recorder(FL.Vocab(voc), args.seed, commit)
        q_model, q_regime = None, None
        if args.arm == "w0s" and args.q_run and "present_q" in args.eval_variants:
            q_model, q_regime = load_q(args.q_run, voc, args.device)
        if args.arm == "w0s_direct" and args.q_run and set(args.eval_variants) & set(EV.DIRECT_Q_VARIANTS):
            q_model, q_regime = load_q(args.q_run, voc, args.device)
        route_records, ctrl_records = [], []
        ev_all = {}
        for reg in args.eval_regimes:
          ev_args = argparse.Namespace(**vars(args))
          ev_args.regime = reg
          nm = f"{args.label or args.arm}@{reg}"
          q_hide = (reg == "I_human") if q_regime == "mix" else (q_regime == "I_human")
          with sdpa_ctx(args.attn):
            args_ = args
            args = ev_args
            if args.arm == "w0s":
                ev = EV.eval_w0s(model, blk_va, V, rec, args, name=nm, q_model=q_model, q_hide=q_hide)
            elif args.arm == "w0s_direct":
                ev = EV.eval_direct(model, blk_va, V, rec, args, name=nm, q_model=q_model, q_hide=q_hide)
            elif args.arm in ("q", "bc") and getattr(model, "route", False):
                ev = EV.eval_ctrl(model, blk_va, V, rec, args, name=nm, collect=ctrl_records)
                if model.act_h:
                    ev["q_act"] = EV.eval_q_action(model, blk_va, V, rec, args, name=nm, table=commit,
                                                   collect=route_records)
                if model.seq_h:
                    ev["q_chain"] = EV.eval_q_chain(model, blk_va, V, rec, args, name=nm, table=commit)
                ev["eval_seconds_ctrl"] = ev["eval_seconds"]
                ev["eval_seconds"] += sum(ev[k]["eval_seconds"] for k in ("q_act", "q_chain") if k in ev)
            elif args.arm in ("q", "bc"):
                ev = EV.eval_ctrl(model, blk_va, V, rec, args, name=nm)
            elif args.arm == "vhat":
                ev = EV.eval_vhat(model, blk_va, rec, args, nm, DT.returns_tensor(blk_va),
                                  fit_lin_floor(blk_tr, returns))
            else:
                ev = EV.eval_w1l(model, blk_va, V, rec, args, name=nm)
            args = args_
          ev_all[reg] = ev
        ev = dict(by_regime=ev_all, eval_seconds=sum(e.get("eval_seconds", 0) for e in ev_all.values()),
                  eval_forward_samples=sum(e.get("eval_forward_samples", 0) for e in ev_all.values()))
        rec.write(run)
        if route_records:      # por ancla, para M4/M5 (q_riskcov): mismas anclas para q-act y la tabla
            EV.save_records(os.path.join(run, "q_act_anchors.npz"), route_records)
        if ctrl_records:
            EV.save_records(os.path.join(run, "q_ctrl_anchors.npz"), ctrl_records)
        if args.device.startswith("cuda"):
            ev["eval_vram_peak_alloc_mb"] = torch.cuda.max_memory_allocated() / 2**20
        if ev.get("eval_seconds"):
            ev["eval_forward_samples_per_s"] = ev.get("eval_forward_samples", 0) / ev["eval_seconds"]
    timing["total_seconds"] = time.perf_counter() - t_all
    timing["peak_rss_mb"] = E.peak_rss_mb()
    E.dump_json(os.path.join(run, "timing.json"), timing)
    E.dump_json(os.path.join(run, "eval_info.json"), ev)
    print(json.dumps(dict(run=run, n_params=n_par, **{k_: timing[k_] for k_ in
                                                     ("step_ms_p50", "train_seconds", "vram_peak_alloc_mb")},
                          eval_seconds=ev.get("eval_seconds"))), flush=True)
    return run


def load_q(run, voc, device):
    ck = torch.load(ckpt_path(run), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    a = argparse.Namespace(**cfg)
    a.arm = "q"
    a.offsets = cfg.get("offsets", DEFAULT_OFFSETS)
    V = DT.Vocab(voc, device="cpu")
    z = torch.zeros(12)
    m = build_model(a, V, z, torch.ones(12), torch.ones(12), torch.ones(len(a.offsets), 12))
    m.load_state_dict(ck["model"])
    m.vocab = DT.Vocab(voc, device=device)
    m.to(device).eval()
    return m, cfg["regime"]


def fit_value_baseline(episodes):
    """OLS sobre ambas perspectivas. La simetría de suma cero fija el intercepto en cero."""
    gram = np.zeros((2, 2), dtype=np.float64)
    rhs = np.zeros(2, dtype=np.float64)
    for stocks, percent, returns in episodes:
        ds = stocks[15:-1, 0].astype(np.float64) - stocks[15:-1, 1]
        dp = percent[15:-1, 0].astype(np.float64) - percent[15:-1, 1]
        x = np.column_stack((ds, dp))
        gram += x.T @ x
        rhs += x.T @ returns[15:-1]
    w = np.linalg.lstsq(gram, rhs, rcond=None)[0]

    def f(rows, p):
        s = 1.0 if p == 0 else -1.0
        return s * (w[0] * (rows[:, 0, E.I_STK] - rows[:, 1, E.I_STK]) + w[1] * (rows[:, 0, 7] - rows[:, 1, 7]))
    return f


def fit_lin_floor(blk_tr, returns):
    def episodes():
        for g in blk_tr.games:
            sl = slice(g["lstart"], g["lstart"] + g["n"])
            rows = blk_tr.R[sl]
            yield (rows[..., E.I_STK].cpu().numpy(), rows[..., 7].cpu().numpy(), returns[sl].cpu().numpy())
    return fit_value_baseline(episodes())


if __name__ == "__main__":
    main()
