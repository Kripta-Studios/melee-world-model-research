"""Diagnostico CPU de un predictor directo aprendido disponible localmente.

Lee exclusivamente train/val mediante las guardas de ``pilot/e1/data.py``. Carga un
``W0SDirect`` entrenado, ejecuta un replay de validacion, convierte sus predicciones
al ``Game`` exacto de slippi-ai y, opcionalmente, hace un paso de Faynt en CPU.

No entrena, no abre test y no selecciona CUDA. Ejemplo (WSL, venv de Faynt)::

  CUDA_VISIBLE_DEVICES='' python research/direct_present/diagnose.py \
    --checkpoint /mnt/d/melee-data/encoder_replica/replica_runs_aaad20c/\
replica_w0direct_prereg_s0_20261121-185518/ckpt.pt \
    --cache /mnt/d/melee-data/cache/e1_smoke \
    --parsed /mnt/d/melee-data/parsed \
    --faynt /home/alvaro/projects/ai/weights/faynt/Faynt-10M-Arena \
    --out research/direct_present/result.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
E1 = ROOT / "pilot" / "e1"
sys.path.insert(0, str(E1))

import adapter_faynt as AF  # noqa: E402
import data as DT  # noqa: E402
import e1common as E  # noqa: E402
import models as MD  # noqa: E402
import train as TR  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--parsed", required=True, help="Directorio de NPZ A6; solo se abre la partida val elegida")
    p.add_argument("--faynt", help="Directorio de pesos Faynt; si se omite no se ejecuta la politica")
    p.add_argument("--out", required=True)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--threads", type=int, default=4)
    return p.parse_args()


def load_direct(checkpoint: Path, cache: Path):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    if cfg.get("arm") != "w0s_direct":
        raise ValueError(f"No es W0SDirect: {cfg.get('arm')}")
    with (cache / "vocab.json").open(encoding="utf-8") as f:
        vocab = DT.Vocab(json.load(f), device="cpu")
    a = SimpleNamespace(**cfg)
    model = TR.build_model(a, vocab, torch.zeros(12), torch.ones(12), torch.ones(12),
                           torch.ones(len(a.offsets), 12))
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return ck, cfg, vocab, model


def npz_characters(z, frame_id: int) -> tuple[int, int]:
    hits = np.flatnonzero(np.asarray(z["frame_id"]) == frame_id)
    if len(hits) != 1:
        raise ValueError(f"frame_id {frame_id}: {len(hits)} filas en NPZ")
    c = np.asarray(z["character"])[hits[0]]
    return int(c[0]), int(c[1])


def faynt_tensors(model, game):
    """Misma transformacion estructurada que melee_llm/bots/bot_faynt.py::_tensors."""
    tb = sys.modules[type(model).__module__]
    buttons = ("A", "B", "X", "Y", "Z", "L", "R", "D_UP")
    core = ("percent", "facing", "x", "y", "action", "invulnerable", "character", "jumps_left",
            "shield_strength", "on_ground")
    nana_fields = ("exists", *core)

    def t(v):
        return torch.as_tensor(v, device="cpu").reshape(1)

    def controller(c):
        return tb.ControllerBatch(
            main_stick=tb.StickBatch(t(c.main_stick.x), t(c.main_stick.y)),
            c_stick=tb.StickBatch(t(c.c_stick.x), t(c.c_stick.y)), shoulder=t(c.shoulder),
            buttons=tb.ButtonsBatch(**{b: t(getattr(c.buttons, b)) for b in buttons}))

    def player(p):
        return tb.PlayerBatch(**{f: t(getattr(p, f)) for f in core}, controller=controller(p.controller),
                              nana=tb.NanaBatch(**{f: t(getattr(p.nana, f)) for f in nana_fields}))

    items = [getattr(game.items, f"item_{i}") for i in range(15)]
    state = tb.GameStateBatch(
        p0=player(game.p0), p1=player(game.p1), stage=t(game.stage),
        randall=tb.RandallBatch(t(game.randall.x), t(game.randall.y)),
        fod_platforms=tb.FoDPlatformsBatch(t(game.fod_platforms.left), t(game.fod_platforms.right)),
        items=tb.ItemsBatch(**{f: torch.stack([t(getattr(it, f)) for it in items], -1)
                               for f in ("exists", "type", "state", "x", "y")}))
    return state


def main() -> None:
    a = parse_args()
    torch.set_num_threads(a.threads)
    if torch.cuda.is_available():
        raise RuntimeError("CUDA visible: este diagnostico exige CUDA_VISIBLE_DEVICES='' y CPU estricta")

    checkpoint, cache, parsed = map(Path, (a.checkpoint, a.cache, a.parsed))
    ck, cfg, vocab, model = load_direct(checkpoint, cache)
    arrs, games = DT.load_cache(str(cache), splits=("val",), max_games={"val": 1},
                                context="research/direct_present CPU validation diagnostic")
    block = DT.Block(arrs, games, device="cpu", keep_view=False)
    game = block.games[0]
    npz_path = parsed / f"{game['sha1']}.npz"
    z = np.load(npz_path, allow_pickle=False)

    hist, hmax = int(cfg["hist"]), int(model.h_max)
    eval_regime = cfg["regime"] if cfg["regime"] in ("I_full", "I_human") else "I_full"
    candidates = np.arange(hist - 1, int(game["n"]) - hmax, dtype=np.int64)
    take = min(int(a.samples), len(candidates))
    local_f = candidates[np.linspace(0, len(candidates) - 1, take, dtype=np.int64)]
    idx = torch.as_tensor(int(game["lstart"]) + local_f)
    win = DT.gather(block.R, idx, -(hist - 1), 1)
    future = DT.gather(block.R, idx, 1, hmax + 1)
    u_seq = DT.ctrl_with_vis(future, eval_regime)
    stage = block.stage[idx]

    t0 = time.perf_counter()
    with torch.inference_mode():
        parts = model(DT.apply_regime(win, eval_regime), u_seq, stage, eval_regime == "I_human")
    direct_ms = (time.perf_counter() - t0) * 1000

    # Ablacion causal: conserva exactamente historia y mandos propios, pero retira toda la secuencia futura rival.
    # Es la informacion que la variante oracle_u posee en replay y que no existe durante juego real.
    u_unk = u_seq.clone()
    u_unk[..., 1, :14] = 0
    u_unk[..., 1, 14] = 0
    with torch.inference_mode():
        parts_unk = model(DT.apply_regime(win, eval_regime), u_unk, stage, eval_regime == "I_human")

    per_h, predicted, counterfactual = {}, {}, {}
    total_other = 0
    for h in model.offsets:
        j = model.offsets.index(h)
        pj = [x[:, j] for x in parts]
        row = model.heads.next_raw(win[:, -1], pj, u_seq[:, h - 1, :, :14], vocab, model.dsd_h[j])
        ai = pj[0].argmax(-1).cpu().numpy()
        _, other = AF.other_mask_from_vocab(ai, vocab.actions)
        truth = block.R[idx + h]
        pred_act = row[..., E.I_ACT]
        action_acc = (pred_act == truth[..., E.I_ACT]).float().mean().item()
        cont_mae = (row[..., :12] - truth[..., :12]).abs().mean().item()
        finite = torch.isfinite(row).all().item()
        per_h[str(h)] = dict(action_accuracy=action_acc, continuous_mae_raw=cont_mae,
                             action_other_rate=float(other.mean()), all_finite=bool(finite))
        pu = [x[:, j] for x in parts_unk]
        row_unk = model.heads.next_raw(win[:, -1], pu, u_unk[:, h - 1, :, :14], vocab, model.dsd_h[j])
        oracle_cls, unk_cls = pj[0].argmax(-1), pu[0].argmax(-1)
        counterfactual[str(h)] = {
            "action_class_changed_fraction": float((oracle_cls != unk_cls).float().mean().item()),
            "continuous_prediction_abs_change_raw": float((row[..., :12] - row_unk[..., :12]).abs().mean().item()),
            "unk_opponent_action_accuracy": float(
                (row_unk[..., E.I_ACT] == truth[..., E.I_ACT]).float().mean().item()),
        }
        predicted[h] = (row.cpu().numpy(), other)
        total_other += int(other.sum())

    # Materializa un Game por muestra al horizonte maximo. La accion OTHER cae a la accion observada en s_F.
    h = 18 if 18 in model.offsets else max(model.offsets)
    rows_h, other_h = predicted[h]
    games_real = []
    stats = AF.PresentStats()
    for k, f in enumerate(local_f):
        chars = npz_characters(z, int(f))
        base = AF.game_from_row(win[k, -1].numpy(), characters=chars, stage_external=int(game["stage"]),
                                frame_id=int(f), items=AF.EMPTY_ITEMS)
        pg = AF.present_game(base, rows_h[k], own_ctrl14=u_seq[k, h - 1, 0, :14].numpy(),
                             opp_ctrl14=u_seq[k, h - 1, 1, :14].numpy(), items=AF.EMPTY_ITEMS,
                             frame_id_present=int(f + h), stage_external=int(game["stage"]),
                             action_is_other=tuple(bool(x) for x in other_h[k]), stats=stats)
        import slippi_ai.types as ST
        games_real.append(AF.to_slippi(pg, ST))

    item_rows = np.asarray(z["item_row"], dtype=np.int64) if "item_row" in z else np.empty(0, np.int64)
    item_frames = set(int(x) for x in item_rows.tolist())
    selected_item_fraction = float(np.mean([int(f + h) in item_frames for f in local_f]))
    leaves = AF.flatten(games_real[0])

    faynt = None
    if a.faynt:
        from transformers import AutoModel
        faynt_path = Path(a.faynt)
        t_load = time.perf_counter()
        policy = AutoModel.from_pretrained(str(faynt_path), trust_remote_code=True).eval().to("cpu")
        load_s = time.perf_counter() - t_load
        state = faynt_tensors(policy, games_real[0])
        generator = torch.Generator(device="cpu").manual_seed(20261124)
        cache_state = policy.init_cache(1, device="cpu")
        t_step = time.perf_counter()
        with torch.inference_mode():
            out = policy.step(game_state_t=state, controller_t=state.p0.controller, cache=cache_state,
                              reset_mask=torch.tensor([True]), temperature=1.0, generator=generator)
        step_ms = (time.perf_counter() - t_step) * 1000
        packed = out.controller.as_packed_tensor().reshape(-1).float().cpu().tolist()
        faynt = dict(path=str(faynt_path), model_sha256=sha256(faynt_path / "model.safetensors"),
                     params=sum(p.numel() for p in policy.parameters()), load_seconds=load_s,
                     one_cold_step_ms=step_ms, output_packed=packed, output_all_finite=bool(np.isfinite(packed).all()))

    result = {
        "status": "schema_viable_closed_loop_unvalidated",
        "scope": "CPU, learned weights, one validation replay, no test",
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "torch": torch.__version__, "threads": a.threads,
                        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "torch_cuda_available": torch.cuda.is_available()},
        "direct": {"checkpoint": str(checkpoint), "sha256": sha256(checkpoint), "step": int(ck["step"]),
                   "val_loss_at_save": float(ck["val_loss"]), "params": sum(p.numel() for p in model.parameters()),
                   "offsets": list(model.offsets), "training_regime": cfg["regime"],
                   "diagnostic_eval_regime": eval_regime,
                   "configured_eval_variants": cfg.get("eval_variants"), "samples": take,
                   "batch_forward_ms": direct_ms, "per_sample_ms": direct_ms / take,
                   "max_sequence_input_scalars_per_sample": hmax * 2 * 15,
                   "max_opponent_future_scalars_per_sample": hmax * 15,
                   "metrics": per_h, "remove_future_opponent_counterfactual": counterfactual},
        "validation_replay": {"sha1": game["sha1"], "split": game["split"], "stage_external": game["stage"],
                              "frames": game["n"], "anchors_used": take,
                              "selected_future_frames_with_items_fraction": selected_item_fraction},
        "game_bridge": {"constructed": len(games_real), "exact_runtime_type": str(type(games_real[0])),
                        "leaf_count": len(leaves), "all_leaf_values_finite": bool(all(
                            not isinstance(v, (float, np.floating)) or np.isfinite(v) for v in leaves.values())),
                        "action_other_fallbacks": stats.other_fallback, "player_actions": stats.n,
                        "items_policy": "EMPTY (predictor has no item head; diagnostic deliberately does not invent them)"},
        "faynt_cpu": faynt,
        "causal_limits": [
            f"claims are limited to the inspected W0SDirect checkpoint with heads {list(model.offsets)}",
            "replacing future opponent controls is technically executable at an available head, but is a distribution shift",
            f"present_q was requested={('present_q' in (cfg.get('eval_variants') or []))} and q_run={cfg.get('q_run')!r}; no learned-q result is established here",
            "future own controls are also replay controls here; a live route must instead feed the actual queued controls",
            "the predictor has no item/projectile head; I0/I1 is an external persistence policy",
            "characters, stage, Randall/FoD context and item slots are supplied by the adapter, not predicted",
            "one cold Faynt step proves schema consumability, not match strength or closed-loop stability",
        ],
    }
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
