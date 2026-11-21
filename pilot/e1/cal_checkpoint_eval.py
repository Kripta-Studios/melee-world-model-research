"""Evaluación exploratoria, acotada y train/val-only de checkpoints CAL ya pagados."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

import data as DT
import e1common as E
import evaluate as EV
import models as MD
import train as TR


RUN_IDS = [
    f"profile_4090_{family}_{arch}_s0"
    for family in ("q", "w0s_ar", "w1l")
    for arch in ("prereg_base", "prereg16_items")
]
SELECTED_SHA1 = [
    "f8511401cb79055777100f731908e6586f56c52e", "a2dfc7d9deab9c82b3aeae5512ef457a1929292f",
    "acbd55f1309758d892662d9070b58db7c6c46022", "3bc53fe5b19a5ac747a72e60cbc793934d7e132e",
    "e63e76ce2afeaf9692d3629faffeca2cc3bea406", "e2e0cb5134a7b3cbc2b7eb918440437b2bac259b",
    "09d708b748d95710b7a7933419548860592fc354", "b1c2bc7d18906a30e87e4d4ae5a83bb9c5ebfdde",
    "ef4a8bf9d73c4525b6fde27691ca104bde6da351", "c76413647a00ba639db86ade557dee1d0e471ddd",
    "85564c4c94f4426252787e9d56a749b694135b24", "09cb62539ca0df711a4d65a8226d2f564cc1a842",
    "cadb864814456ff6b60db1cc8f0de3eec777d5dd", "250e5fb952eff5b0207338e3310fa4b3946efd1c",
    "60fa6a5efe50c5c526087655218e61b9c8100e41", "888989440078c4d09bad36b0175b5b81c0d94032",
    "64451d392e5faea005754445e0de9b65bd9fdb94", "9fb8ee0d9eb17869f05d536286e93c7a88d4a1d8",
    "c7380eb9dfcefc6bc86a547e23bed3e03b361c0f", "2dd43cd24c438cc926ee4376fa05a5996ae0cab9",
    "86e7d497dc0a871af0a41cd2845f325d2b273d54", "0b585caac786621e8183ac0abbb377642a1b6fdb",
    "f39118eea93f1576d130e14a8ae7dea260cc1e7a", "5be3763231e28622c6ee0eb9b6efb536e4ab66c4",
]
REQUIRED_FILES = ("ckpt.pt", "config.json", "timing.json")
GAME_SALT = "E1-cal-exploratory-v1"
ANCHOR_SALT = "E1-cal-anchor-v1"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_games(games: list[dict], count: int = 24) -> list[dict]:
    val = [g for g in games if g.get("split") == "val"]
    val.sort(key=lambda g: digest(f"{GAME_SALT}|{g['sha1']}"))
    if len(val) < count:
        raise ValueError(f"solo {len(val)} partidas val; se requieren {count}")
    return val[:count]


def select_anchors(game: dict, count: int = 256) -> np.ndarray:
    candidates = list(range(E.ANCHOR_HIST - 1, int(game["n"]) - 13))
    if len(candidates) < count:
        raise ValueError(f"{game['sha1']} solo tiene {len(candidates)} anclas comunes")
    chosen = sorted(candidates, key=lambda f: digest(f"{ANCHOR_SALT}|{game['sha1']}|{f}"))[:count]
    return np.asarray(sorted(chosen), dtype=np.int64)


def _expected(run_id: str) -> tuple[str, str]:
    family = next((x for x in ("w0s_ar", "w1l", "q") if f"_{x}_" in run_id), None)
    arch = next((x for x in ("prereg16_items", "prereg_base") if f"_{x}_" in run_id), None)
    if family is None or arch is None:
        raise ValueError(f"run id no reconocido: {run_id}")
    return family, arch


def inventory(root: str | Path, run_ids: list[str] | None = None) -> list[dict]:
    root = Path(root)
    rows = []
    for run_id in run_ids or RUN_IDS:
        family, arch = _expected(run_id)
        run = root / run_id
        missing = [name for name in REQUIRED_FILES if not (run / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{run_id}: faltan {missing}")
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        expected_arm = {"q": "q", "w0s_ar": "w0s", "w1l": "w1l"}[family]
        expected_enc = "prereg16" if arch == "prereg16_items" else "prereg"
        checks = dict(arm=expected_arm, enc_kind=expected_enc, seed=0, batch=1024,
                      precision="fp32", attn="math", tf32=False)
        for key, expected in checks.items():
            if cfg.get(key) != expected:
                raise ValueError(f"{run_id}: {key}={cfg.get(key)!r} != {expected!r}")
        if int(cfg.get("total_steps", cfg.get("max_steps", -1))) != 2000:
            raise ValueError(f"{run_id}: pasos distintos de 2000")
        if cfg.get("test_games") or cfg.get("contains_test") is True:
            raise ValueError(f"{run_id}: config contiene test")
        if not cfg.get("train_games") or not cfg.get("val_games"):
            raise ValueError(f"{run_id}: faltan listas train/val")
        for name in REQUIRED_FILES:
            path = run / name
            rows.append(dict(run=run_id, family=family, architecture=arch, file=name,
                             path=str(path), bytes=path.stat().st_size, sha256=file_sha256(path)))
    return rows


def validate_config_splits(root: str | Path, index: dict, run_ids: list[str] | None = None) -> None:
    expected = {
        split: [g["sha1"] for g in index["games"] if g.get("split") == split]
        for split in ("train", "val")
    }
    for run_id in run_ids or RUN_IDS:
        cfg = json.loads(Path(root, run_id, "config.json").read_text(encoding="utf-8"))
        for split in ("train", "val"):
            actual = cfg.get(f"{split}_games")
            if actual != expected[split]:
                raise ValueError(f"{run_id}: lista {split}_games no coincide exactamente con cache")


def categorical_stats(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> dict:
    pred = logits.argmax(-1)
    nll = Fn.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1),
                           reduction="none").reshape_as(targets)
    m = mask.bool()
    return dict(n=int(m.sum()), correct=int(((pred == targets) & m).sum()),
                nll_sum=float(nll[m].sum()) if m.any() else 0.0)


def load_checkpoint_model(run_dir: str | Path, V: DT.Vocab, device: str):
    run = Path(run_dir)
    external = json.loads((run / "config.json").read_text(encoding="utf-8"))
    ck = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=False)
    embedded = ck.get("config")
    if not isinstance(embedded, dict):
        raise ValueError(f"{run}: checkpoint sin config embebida")
    for key in ("arm", "enc_kind", "seed", "batch", "precision", "attn", "tf32", "total_steps"):
        if external.get(key) != embedded.get(key):
            raise ValueError(f"{run}: config externa/embebida difiere en {key}")
    cfg = dict(embedded)
    cfg["device"] = device
    cfg["offsets"] = list(cfg.get("offsets", TR.DEFAULT_OFFSETS))
    args = argparse.Namespace(**cfg)
    zeros, ones = torch.zeros(12), torch.ones(12)
    model = TR.build_model(args, V, zeros, ones, ones, torch.ones(len(args.offsets), 12))
    model.load_state_dict(ck["model"], strict=True)
    if hasattr(model, "copy_bits"):
        model.vocab = V
    return model.to(device).eval(), external


def _metric_row(run_id, architecture, family, game, metric, h, variant, n, value):
    return dict(run=run_id, architecture=architecture, family=family, seed=0, split="val", game=game,
                metric=metric, h=int(h), variant=variant, subset="all" if family == "q" else "event",
                n=int(n), value=float(value) if value is not None else None)


@torch.no_grad()
def eval_q_checkpoint(model, blk, V, anchors_by_game, architecture, run_id, device, batch=512):
    rows = []
    for game in blk.games:
        f = np.asarray(anchors_by_game[game["sha1"]], dtype=np.int64)
        sums = {h: [0.0, 0] for h in (7, 13)}
        for port in (0, 1):
            self_port = 1 - port
            for c0 in range(0, len(f), batch):
                fb = f[c0:c0 + batch]
                idx = torch.as_tensor(game["lstart"] + fb, device=blk.R.device)
                sp = torch.full((len(idx),), self_port, dtype=torch.long, device=blk.R.device)
                win = DT.persp(DT.gather(blk.R, idx, -15, 1), sp).to(device)
                stage = blk.stage[idx].to(device)
                outs = model(win, stage, False)
                for h in (7, 13):
                    hi = model.horizons.index(h)
                    target = blk.R[idx + h, port].to(device)
                    bits = target[:, E.CTRL0:E.CTRL0 + 8]
                    st = V.stick(target[:, E.CTRL0 + 8], target[:, E.CTRL0 + 9])
                    cs = V.cstick(target[:, E.CTRL0 + 10], target[:, E.CTRL0 + 11])
                    nll = Fn.binary_cross_entropy_with_logits(outs[0][:, hi].float(), bits.float(),
                                                               reduction="none").sum(-1)
                    nll = nll + Fn.cross_entropy(outs[1][:, hi].float(), st, reduction="none")
                    nll = nll + Fn.cross_entropy(outs[2][:, hi].float(), cs, reduction="none")
                    sums[h][0] += float(nll.sum())
                    sums[h][1] += len(nll)
        for h, (total, n) in sums.items():
            rows.append(_metric_row(run_id, architecture, "q", game["sha1"], "controller_nll", h,
                                    "I_full", n, total / n))
    return rows


def _event_mask(game, f, h, device):
    return torch.as_tensor(np.stack([DT.C.event_masks(game["view"], p, f, h)["event"] for p in (0, 1)], 1),
                           dtype=torch.bool, device=device)


def _append_action_metrics(rows, logits, targets, mask, run_id, architecture, family, game, h, variant):
    s = categorical_stats(logits, targets, mask)
    n = s["n"]
    rows.append(_metric_row(run_id, architecture, family, game, "action_error", h, variant, n,
                            (1 - s["correct"] / n) if n else None))
    rows.append(_metric_row(run_id, architecture, family, game, "action_nll", h, variant, n,
                            (s["nll_sum"] / n) if n else None))


@torch.no_grad()
def eval_w0_checkpoint(model, blk, V, anchors_by_game, architecture, run_id, device, batch=512):
    rows = []
    for game in blk.games:
        f = np.asarray(anchors_by_game[game["sha1"]], dtype=np.int64)
        accum = {h: [] for h in (4, 8)}
        targets = {h: [] for h in (4, 8)}
        masks = {h: [] for h in (4, 8)}
        for c0 in range(0, len(f), batch):
            fb = f[c0:c0 + batch]
            idx = torch.as_tensor(game["lstart"] + fb, device=blk.R.device)
            win = DT.gather(blk.R, idx, -15, 1).to(device)
            fut = DT.gather(blk.R, idx, 1, 9)[..., E.CTRL0:E.CTRL0 + E.N_CTRL].to(device)
            stage = blk.stage[idx].to(device)
            for k in range(1, 9):
                raw_u = fut[:, k - 1]
                u = torch.cat([raw_u, torch.ones_like(raw_u[..., :1])], -1)
                parts = model(win, u, stage, False)
                if k in accum:
                    target = blk.R[idx + k].to(device)
                    accum[k].append(parts[0].float())
                    targets[k].append(V.act(target[..., E.I_ACT]).clamp(max=model.heads.n_act - 1))
                    masks[k].append(_event_mask(game, fb, k, device))
                new = model.heads.next_raw(win[:, -1], parts, raw_u, V, model.dsd)
                win = torch.cat([win[:, 1:], new[:, None]], 1)
        for h in (4, 8):
            _append_action_metrics(rows, torch.cat(accum[h]), torch.cat(targets[h]), torch.cat(masks[h]),
                                   run_id, architecture, "w0s_ar", game["sha1"], h, "oracle_u")
    return rows


@torch.no_grad()
def eval_w0_present_q(model, q_model, blk, V, anchors_by_game, architecture, run_id, device,
                      batch=64, K=8, rng_seed=20261121):
    """W0 present_q using the existing closed-loop sampler and the K-sample probability mixture."""
    rows = []
    gen = torch.Generator(device=next(model.parameters()).device).manual_seed(rng_seed)
    for game in blk.games:
        f = np.asarray(anchors_by_game[game["sha1"]], dtype=np.int64)
        probs = {h: [] for h in (4, 8)}
        targets = {h: [] for h in (4, 8)}
        masks = {h: [] for h in (4, 8)}
        for p in (0, 1):
            for c0 in range(0, len(f), batch):
                fb = f[c0:c0 + batch]
                idx = torch.as_tensor(game["lstart"] + fb, device=blk.R.device)
                sp = torch.full((len(idx),), p, dtype=torch.long, device=blk.R.device)
                win0 = DT.persp(DT.gather(blk.R, idx, -15, 1), sp).to(device)
                fut = DT.persp(DT.gather(blk.R, idx, 1, 9)[..., E.CTRL0:E.CTRL0 + E.N_CTRL], sp).to(device)
                win = win0.repeat_interleave(K, 0)
                stage = blk.stage[idx].to(device).repeat_interleave(K, 0)
                for k in range(1, 9):
                    raw_u = fut[:, k - 1].repeat_interleave(K, 0)
                    u = torch.cat([raw_u, torch.ones_like(raw_u[..., :1])], -1)
                    u[:, 1, :14] = EV.sample_q(
                        q_model, DT.apply_regime(win, "I_full"), stage, V,
                        win[:, -1, 1, E.CTRL0:E.CTRL0 + E.N_CTRL], gen, False)
                    parts = model(win, u, stage, False)
                    if k in probs:
                        pm = Fn.softmax(parts[0].float(), -1).reshape(len(idx), K, 2, -1).mean(1)
                        target = DT.persp(blk.R[idx + k], sp).to(device)
                        target = V.act(target[..., E.I_ACT]).clamp(max=model.heads.n_act - 1)
                        mask = _event_mask(game, fb, k, device)
                        if p == 1:
                            mask = mask.flip(-1)
                        probs[k].append(pm)
                        targets[k].append(target)
                        masks[k].append(mask)
                    new = model.heads.next_raw(win[:, -1], parts, u[..., :14], V, model.dsd)
                    win = torch.cat([win[:, 1:], new[:, None]], 1)
        for h in (4, 8):
            pr = torch.cat(probs[h])
            ya = torch.cat(targets[h])
            mask = torch.cat(masks[h]).bool()
            pred = pr.argmax(-1)
            n = int(mask.sum())
            correct = int(((pred == ya) & mask).sum())
            nll_sum = float((-torch.log(pr.clamp_min(1e-12)).gather(-1, ya[..., None])[..., 0])[mask].sum()) \
                if n else 0.0
            rows.append(_metric_row(run_id, architecture, "w0s_ar", game["sha1"], "action_error", h,
                                    "present_q_mix", n, (1 - correct / n) if n else None))
            rows.append(_metric_row(run_id, architecture, "w0s_ar", game["sha1"], "action_nll", h,
                                    "present_q_mix", n, (nll_sum / n) if n else None))
    return rows


@torch.no_grad()
def eval_w1_checkpoint(model, blk, V, anchors_by_game, architecture, run_id, device, batch=512):
    rows = []
    k, nb, future_blocks = model.k, model.nb, 2
    for game in blk.games:
        f = np.asarray(anchors_by_game[game["sha1"]], dtype=np.int64)
        accum = {h: [] for h in (4, 8)}
        targets = {h: [] for h in (4, 8)}
        masks = {h: [] for h in (4, 8)}
        for c0 in range(0, len(f), batch):
            fb = f[c0:c0 + batch]
            idx = torch.as_tensor(game["lstart"] + fb, device=blk.R.device)
            seq = DT.gather(blk.R, idx, -15, 9).to(device)
            stage = blk.stage[idx].to(device)
            win = seq[:, :16]
            hist_acts = MD.ctrl_raw_vis(win[:, k:], False)
            fut = MD.ctrl_raw_vis(seq[:, 16:24], False)
            tacts = torch.cat([hist_acts, fut], 1).reshape(len(idx), nb - 1 + future_blocks, k, 2, MD.CTRL_DIM)
            _, z_all = model.enc(MD.to_blocks(seq, k), stage)
            zf = model.rollout(z_all[:, :nb], tacts, future_blocks)
            for h in (4, 8):
                parts = model.decode(zf[:, h // k - 1])
                target = seq[:, 16 + h - 1]
                accum[h].append(parts[0].float())
                targets[h].append(V.act(target[..., E.I_ACT]).clamp(max=model.n_act - 1))
                masks[h].append(_event_mask(game, fb, h, device))
        for h in (4, 8):
            _append_action_metrics(rows, torch.cat(accum[h]), torch.cat(targets[h]), torch.cat(masks[h]),
                                   run_id, architecture, "w1l", game["sha1"], h, "oracle_u")
    return rows


def paired_summary(rows: list[dict]) -> list[dict]:
    keys = ("family", "game", "metric", "h", "variant")
    grouped: dict[tuple, dict[str, dict]] = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        grouped.setdefault(key, {})[row["architecture"]] = row
    out = []
    for key, pair in grouped.items():
        if set(pair) != {"prereg_base", "prereg16_items"}:
            raise ValueError(f"par incompleto: {key}")
        base, alt = pair["prereg_base"], pair["prereg16_items"]
        if int(base["n"]) != int(alt["n"]):
            raise ValueError(f"n no emparejado: {key}: {base['n']} != {alt['n']}")
        if int(base["n"]) == 0:
            continue
        out.append(dict(zip(keys, key), n=int(base["n"]), base=float(base["value"]),
                        alternative=float(alt["value"]), delta=float(alt["value"] - base["value"])))
    return out


def aggregate_paired(paired: list[dict], bootstrap: int = 10_000, seed: int = 20261121) -> list[dict]:
    groups: dict[tuple, dict[str, list[float]]] = {}
    for row in paired:
        key = (row["family"], row["metric"], row["variant"])
        groups.setdefault(key, {}).setdefault(row["game"], []).append(float(row["delta"]))
    rng = np.random.default_rng(seed)
    out = []
    for (family, metric, variant), games in sorted(groups.items()):
        game_ids = sorted(games)
        values = np.asarray([np.mean(games[g]) for g in game_ids], dtype=np.float64)
        if not len(values):
            continue
        samples = values[rng.integers(0, len(values), size=(bootstrap, len(values)))].mean(1)
        out.append(dict(family=family, metric=metric, variant=variant, n_games=len(values),
                        delta_mean=float(values.mean()), ci95_low=float(np.quantile(samples, 0.025)),
                        ci95_high=float(np.quantile(samples, 0.975)), seed=seed, bootstrap=bootstrap))
    return out


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError(f"sin filas para {path}")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts", default="D:/melee-data/runpod_cal_checkpoint")
    ap.add_argument("--cache", default="D:/melee-data/cache/e1_v1_trval")
    ap.add_argument("--projectiles", default="D:/melee-data/cache/e1_v1_trval_items/projectiles.npy")
    ap.add_argument("--out", default="D:/melee-data/runpod_cal_checkpoint/evaluation")
    ap.add_argument("--evidence-dir", default="evidence/E1/reduced_predictability/cal_checkpoint_exploratory")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--deadline-seconds", type=float, default=1800)
    return ap


def _dump(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(value, fh, indent=2, ensure_ascii=False, allow_nan=False)


def main(argv=None):
    args = build_parser().parse_args(argv)
    t0 = time.perf_counter()
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA solicitado pero no disponible")
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    artifact_rows = inventory(args.artifacts)
    index = json.loads(Path(args.cache, "index.json").read_text(encoding="utf-8"))
    validate_config_splits(args.artifacts, index)
    selected = select_games(index["games"])
    selected_sha1 = [g["sha1"] for g in selected]
    if selected_sha1 != SELECTED_SHA1:
        raise ValueError("la selección actual no coincide con el protocolo fijado")
    anchors = {g["sha1"]: select_anchors(g) for g in selected}

    arrs, games = DT.load_cache(args.cache, allow_test=False, context="cal_checkpoint_eval.py",
                                projectiles_path=args.projectiles)
    by_sha = {g["sha1"]: g for g in games}
    if any(by_sha[s]["split"] != "val" for s in SELECTED_SHA1):
        raise ValueError("selección contiene split no-val")
    blk = DT.Block(arrs, [by_sha[s] for s in SELECTED_SHA1], device="cpu", keep_view=True)
    del arrs
    voc = json.loads(Path(args.cache, "vocab.json").read_text(encoding="utf-8"))
    V = DT.Vocab(voc, device=args.device)

    all_rows, timings = [], []
    for run_id in RUN_IDS:
        elapsed = time.perf_counter() - t0
        if elapsed >= args.deadline_seconds:
            raise TimeoutError(f"deadline antes de {run_id}: {elapsed:.1f}s")
        family, architecture = _expected(run_id)
        run_t0 = time.perf_counter()
        model, cfg = load_checkpoint_model(Path(args.artifacts, run_id), V, args.device)
        if family == "q":
            rows = eval_q_checkpoint(model, blk, V, anchors, architecture, run_id, args.device, args.batch)
            forward_samples = len(SELECTED_SHA1) * 256 * 2
        elif family == "w0s_ar":
            rows = eval_w0_checkpoint(model, blk, V, anchors, architecture, run_id, args.device, args.batch)
            forward_samples = len(SELECTED_SHA1) * 256 * 8
        else:
            rows = eval_w1_checkpoint(model, blk, V, anchors, architecture, run_id, args.device, args.batch)
            forward_samples = len(SELECTED_SHA1) * 256 * 2
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        seconds = time.perf_counter() - run_t0
        all_rows.extend(rows)
        timings.append(dict(run=run_id, family=family, architecture=architecture, seconds=seconds,
                            anchors=len(SELECTED_SHA1) * 256, forward_samples=forward_samples,
                            forward_samples_per_s=forward_samples / seconds))
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    core_seconds = time.perf_counter() - t0
    present_q_info = dict(status="OMITTED_BUDGET", K=8, rng_seed=20261121,
                          rule="core <=1200s and >=480s remain")
    if core_seconds <= 1200 and args.deadline_seconds - core_seconds >= 480:
        present_t0 = time.perf_counter()
        for architecture in ("prereg_base", "prereg16_items"):
            q_run = f"profile_4090_q_{architecture}_s0"
            w_run = f"profile_4090_w0s_ar_{architecture}_s0"
            q_model, _ = load_checkpoint_model(Path(args.artifacts, q_run), V, args.device)
            w_model, _ = load_checkpoint_model(Path(args.artifacts, w_run), V, args.device)
            run_t0 = time.perf_counter()
            rows = eval_w0_present_q(w_model, q_model, blk, V, anchors, architecture, w_run,
                                     args.device, batch=min(args.batch, 64), K=8, rng_seed=20261121)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            seconds = time.perf_counter() - run_t0
            all_rows.extend(rows)
            paired_model_samples = len(SELECTED_SHA1) * 256 * 2 * 8 * 8 * 2
            timings.append(dict(run=w_run, family="w0s_ar", architecture=architecture,
                                variant="present_q_mix", seconds=seconds,
                                anchors=len(SELECTED_SHA1) * 256,
                                paired_model_forward_samples=paired_model_samples,
                                paired_model_forward_samples_per_s=paired_model_samples / seconds))
            del q_model, w_model
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
            if time.perf_counter() - t0 >= args.deadline_seconds:
                raise TimeoutError("deadline durante present_q")
        present_q_info = dict(status="COMPLETED", K=8, rng_seed=20261121,
                              seconds=time.perf_counter() - present_t0,
                              aggregation="mean probability across K; both perspectives and ports")

    paired = paired_summary(all_rows)
    aggregate = aggregate_paired(paired)
    total_seconds = time.perf_counter() - t0
    out = Path(args.out)
    evidence = Path(args.evidence_dir)
    out.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "metrics_per_game.csv", all_rows)
    _write_csv(out / "paired_deltas.csv", paired)
    evidence_rows = [dict(row, game=row["game"][:10]) for row in all_rows]
    evidence_paired = [dict(row, game=row["game"][:10]) for row in paired]
    _write_csv(evidence / "metrics_per_game.csv", evidence_rows)
    _write_csv(evidence / "paired_deltas.csv", evidence_paired)
    evidence_outputs = {
        name: {"sha256": file_sha256(evidence / name), "rows": len(rows)}
        for name, rows in (("metrics_per_game.csv", evidence_rows), ("paired_deltas.csv", evidence_paired))
    }
    result = dict(schema="E1-cal-checkpoint-exploratory-v1", status="EXPLORATORY_ONE_SEED",
                  contains_test=False, cache_splits=["train", "val"], evaluation_split="val",
                  games=[s[:10] for s in SELECTED_SHA1], game_id_policy="sha1[:10]", anchors_per_game=256,
                  seed=0, metrics=aggregate, timing=timings, total_seconds=total_seconds,
                  device=args.device, torch=torch.__version__, threads=args.threads, batch=args.batch,
                  peak_vram_mib=(torch.cuda.max_memory_allocated() / 2**20) if args.device.startswith("cuda") else None,
                  peak_rss_mib=E.peak_rss_mb(), billable_cost_usd=0.0,
                  bootstrap_rng=dict(seed=20261121,
                                     scheme="single NumPy generator consumed in sorted family/metric/variant order"),
                  present_q=present_q_info,
                  artifacts=artifact_rows, evidence_outputs=evidence_outputs)
    _dump(out / "result.json", result)
    _dump(evidence / "result.json", result)
    _dump(evidence / "input_manifest.json", artifact_rows)
    print(json.dumps(dict(out=str(out), evidence=str(evidence), total_seconds=total_seconds,
                          peak_vram_mib=result["peak_vram_mib"], metrics=aggregate), ensure_ascii=False))
    return result


if __name__ == "__main__":
    main()
