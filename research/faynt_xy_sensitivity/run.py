#!/usr/bin/env python3
"""Offline oracle sensitivity of Faynt Arena to the opponent's next x/y.

This is deliberately *not* a deployable predictor.  On validation replays it
compares the ordinary observation at frame F with a counterfactual copy in
which only p1.x and p1.y are replaced by their realized values at F+1.  Both
branches start from byte-identical rolling KV history and use the same current
recorded controller.  Test/independent data are rejected.

The script is meant to run under WSL on CPU.  Example (the defaults used for
the checked-in result):

  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    python research/faynt_xy_sensitivity/run.py
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E1 = REPO / "pilot" / "e1"
sys.path.insert(0, str(E1))
import adapter_faynt as AD  # noqa: E402
import e1common as E  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="/mnt/d/melee-data/cache/e1_v1_trval_items")
    p.add_argument("--model", default="/home/alvaro/projects/ai/weights/faynt/Faynt-10M-Arena")
    p.add_argument("--out", default=str(HERE))
    p.add_argument("--n-games", type=int, default=8)
    p.add_argument("--anchor-stride", type=int, default=8)
    p.add_argument("--warmup", type=int, default=256)
    p.add_argument("--selection-seed", type=int, default=20261124)
    p.add_argument("--sampling-seed", type=int, default=48151623)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--game-index", type=int, default=None,
                   help="Internal resumable shard: index within the seeded n-game selection")
    p.add_argument("--rows-out", default=None,
                   help="Internal resumable shard output (anonymous per-anchor metrics)")
    p.add_argument("--merge-shards", default=None,
                   help="Merge shard_*.json files without loading the model")
    return p.parse_args(argv)


def wsl_path(value: str) -> Path:
    value = value.replace("\\", "/")
    if len(value) >= 3 and value[1:3] == ":/":
        return Path("/mnt") / value[0].lower() / value[3:]
    return Path(value)


def select_validation_games(cache: Path, n: int, seed: int) -> list[dict]:
    with (cache / "index.json").open(encoding="utf-8") as fh:
        index = json.load(fh)
    games = [g for g in index["games"] if g.get("split") == "val"]
    E.assert_split_allowed(games, allow_test=False, context="faynt_xy_sensitivity")
    if any("independent" in str(g.get("source_dir", "")).lower() for g in games):
        raise E.TestSplitAccess("independent/test source in candidate validation games")
    if not 1 <= n <= len(games):
        raise ValueError(f"--n-games must be in [1, {len(games)}]")
    rng = random.Random(seed)
    return [games[i] for i in sorted(rng.sample(range(len(games)), n))]


def tensorize_game(game, tb, torch):
    """Convert one adapter mirror Game to the model's [batch=1] records."""

    def scalar(value):
        return torch.as_tensor(value, device="cpu").reshape(1)

    def buttons(value):
        return tb.ButtonsBatch(**{name: scalar(getattr(value, name)) for name in AD.FAYNT_BUTTONS})

    def stick(value):
        return tb.StickBatch(x=scalar(value.x), y=scalar(value.y))

    def controller(value):
        return tb.ControllerBatch(
            main_stick=stick(value.main_stick), c_stick=stick(value.c_stick),
            shoulder=scalar(value.shoulder), buttons=buttons(value.buttons),
        )

    def nana(value):
        names = ("exists", "percent", "facing", "x", "y", "action", "invulnerable", "character",
                 "jumps_left", "shield_strength", "on_ground")
        return tb.NanaBatch(**{name: scalar(getattr(value, name)) for name in names})

    def player(value):
        names = ("percent", "facing", "x", "y", "action", "invulnerable", "character", "jumps_left",
                 "shield_strength", "on_ground")
        return tb.PlayerBatch(**{name: scalar(getattr(value, name)) for name in names},
                              controller=controller(value.controller), nana=nana(value.nana))

    slots = [getattr(game.items, f"item_{i}") for i in range(AD.MAX_ITEMS)]
    items = tb.ItemsBatch(**{
        name: torch.stack([scalar(getattr(item, name)) for item in slots], dim=-1).reshape(1, AD.MAX_ITEMS)
        for name in AD.ITEM_FIELDS_FAYNT
    })
    return tb.GameStateBatch(
        p0=player(game.p0), p1=player(game.p1), stage=scalar(game.stage),
        randall=tb.RandallBatch(x=scalar(game.randall.x), y=scalar(game.randall.y)),
        fod_platforms=tb.FoDPlatformsBatch(left=scalar(game.fod_platforms.left),
                                           right=scalar(game.fod_platforms.right)),
        items=items,
    )


def clone_cache(cache):
    return type(cache)(**{f.name: getattr(cache, f.name).clone() for f in dataclasses.fields(cache)})


def cache_equal(a, b, torch) -> bool:
    """Byte equality for an exact clone (unlike torch.equal, NaN payloads compare equal)."""
    return all(torch.equal(getattr(a, f.name).contiguous().view(torch.uint8),
                           getattr(b, f.name).contiguous().view(torch.uint8))
               for f in dataclasses.fields(a))


def assert_valid_cache_finite(cache, torch) -> None:
    """Check finite KV values only in history slots marked valid by the cache."""
    capacity = int(cache.keys.shape[2])
    lengths = cache.valid_length.reshape(-1)
    if bool((lengths < 0).any()) or bool((lengths > capacity).any()):
        raise AssertionError(f"invalid cache lengths: {lengths.tolist()}, capacity={capacity}")
    for name in ("keys", "values"):
        value = getattr(cache, name)
        for batch_i, length_tensor in enumerate(lengths):
            length = int(length_tensor.item())
            finite = torch.isfinite(value[:, batch_i, :length])
            if not bool(finite.all()):
                raise AssertionError(f"non-finite values in valid cache field {name}, batch {batch_i}: "
                                     f"{int((~finite).sum().item())}/{finite.numel()}")


def assert_only_xy_changed(base, oracle, torch):
    """Structural guard: no tensor leaf outside p1.x/y may change."""
    changed = []

    def walk(a, b, path=""):
        if isinstance(a, torch.Tensor):
            if not torch.equal(a, b):
                changed.append(path)
            return
        if dataclasses.is_dataclass(a) and not isinstance(a, type):
            for f in dataclasses.fields(a):
                walk(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}" if path else f.name)
            return
        raise TypeError(f"unexpected batch node {type(a).__name__} at {path}")

    walk(base, oracle)
    if not set(changed).issubset({"p1.x", "p1.y"}):
        raise AssertionError(f"oracle changed forbidden fields: {changed}")


def assert_tree_finite(value, torch, label: str) -> None:
    bad = []

    def walk(node, path=""):
        if isinstance(node, torch.Tensor):
            if (node.is_floating_point() or node.is_complex()) and not bool(torch.isfinite(node).all()):
                bad.append(path or "<root>")
            return
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            for field in dataclasses.fields(node):
                walk(getattr(node, field.name), f"{path}.{field.name}" if path else field.name)
            return
        raise TypeError(f"unexpected node {type(node).__name__} in {label} at {path}")

    walk(value)
    if bad:
        raise AssertionError(f"non-finite tensor leaves in {label}: {bad}")


def labels_tuple(output) -> tuple[int, int]:
    return (int(output.labels.buttons.item()), int(output.labels.main_stick.item()))


def probability_metrics(a, b, torch) -> dict[str, float]:
    if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        raise AssertionError("non-finite controller logits")
    pa, pb = torch.softmax(a.float(), dim=-1), torch.softmax(b.float(), dim=-1)
    middle = (pa + pb) * 0.5
    eps = torch.finfo(torch.float32).tiny
    js = 0.5 * ((pa * ((pa + eps).log() - (middle + eps).log())).sum()
                + (pb * ((pb + eps).log() - (middle + eps).log())).sum())
    d = (a.float() - b.float()).reshape(-1)
    return {
        "mean_abs_logit_delta": float(d.abs().mean()),
        "rms_logit_delta": float(torch.sqrt(torch.mean(d * d))),
        "max_abs_logit_delta": float(d.abs().max()),
        "total_variation": float(0.5 * (pa - pb).abs().sum()),
        "jensen_shannon_nats": float(js),
    }


def quantiles(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p90": float(np.percentile(a, 90)), "p99": float(np.percentile(a, 99)),
            "max": float(a.max())}


def cluster_bootstrap_ci(per_game: list[tuple[int, int]], seed: int, reps: int = 20000) -> list[float]:
    """Percentile CI resampling games; tuple is (changes, anchors)."""
    rng = np.random.default_rng(seed)
    pairs = np.asarray(per_game, dtype=np.int64)
    out = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        sample = pairs[rng.integers(0, len(pairs), len(pairs))].sum(axis=0)
        out[i] = sample[0] / sample[1]
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def summarize(rows: list[dict], games: list[dict], meta: dict) -> dict:
    n = len(rows)
    result = {"warning": "SENSIBILIDAD CON ORACULO; NO DESPLEGABLE",
              "design": meta, "n_anchors": n, "n_games": len(games)}
    for family in ("greedy", "coupled_sample"):
        block = {}
        for field in ("any", "buttons", "main_stick"):
            key = f"{family}_{field}_changed"
            changes = sum(r[key] for r in rows)
            by_game = [(sum(r[key] for r in rows if r["game"] == gi),
                        sum(1 for r in rows if r["game"] == gi)) for gi in range(len(games))]
            block[field] = {"n": changes, "rate": changes / n,
                            "game_cluster_bootstrap_95ci": cluster_bootstrap_ci(by_game, meta["selection_seed"] + len(key))}
        result[family] = block
    result["oracle_displacement"] = {k: quantiles([r[k] for r in rows]) for k in ("abs_dx", "abs_dy", "distance")}
    result["logits"] = {}
    for component in ("buttons", "main_stick"):
        result["logits"][component] = {
            metric: quantiles([r[f"{component}_{metric}"] for r in rows])
            for metric in ("mean_abs_logit_delta", "rms_logit_delta", "max_abs_logit_delta",
                           "total_variation", "jensen_shannon_nats")
        }
    bins = [(0.0, 0.25), (0.25, 1.0), (1.0, 3.0), (3.0, math.inf)]
    result["greedy_by_displacement"] = []
    for lo, hi in bins:
        part = [r for r in rows if lo <= r["distance"] < hi]
        result["greedy_by_displacement"].append({"range": [lo, None if math.isinf(hi) else hi], "n": len(part),
                                                  "any_change_rate": sum(r["greedy_any_changed"] for r in part) / len(part) if part else None})
    result["per_game"] = [{"game": gi, "anchors": sum(r["game"] == gi for r in rows),
                            "greedy_any_change_rate": statistics.mean(r["greedy_any_changed"] for r in rows if r["game"] == gi),
                            "coupled_sample_any_change_rate": statistics.mean(r["coupled_sample_any_changed"] for r in rows if r["game"] == gi)}
                           for gi in range(len(games))]
    return result


def markdown(summary: dict) -> str:
    g = summary["greedy"]["any"]
    s = summary["coupled_sample"]["any"]
    d = summary["oracle_displacement"]["distance"]
    tvb = summary["logits"]["buttons"]["total_variation"]
    tvs = summary["logits"]["main_stick"]["total_variation"]
    ci_g = g["game_cluster_bootstrap_95ci"]
    ci_s = s["game_cluster_bootstrap_95ci"]
    lines = [
        "# Sensibilidad x/y de Faynt-10M-Arena",
        "",
        "> **SENSIBILIDAD CON ORÁCULO; NUNCA DESPLEGABLE.** Se usa la posición verdadera del rival en F+1.",
        "",
        "## Resultado",
        "",
        f"En {summary['n_anchors']:,} anclas de {summary['n_games']} replays reales de validación Fox–Fox, cambiar "
        f"únicamente `p1.x,y` de F por sus valores realizados en F+1 cambió la acción greedy en "
        f"**{100*g['rate']:.3f}%** de los frames (IC 95% por bootstrap de partidas: "
        f"{100*ci_g[0]:.3f}%–{100*ci_g[1]:.3f}%). Con muestreo acoplado —la misma aleatoriedad en ambas ramas— "
        f"cambió **{100*s['rate']:.3f}%** (IC: {100*ci_s[0]:.3f}%–{100*ci_s[1]:.3f}%).",
        "",
        f"El desplazamiento realizado del rival tuvo mediana {d['p50']:.3f} unidades y p99 {d['p99']:.3f}. "
        f"La distancia de variación total media de los logits fue {tvb['mean']:.6f} para botones y "
        f"{tvs['mean']:.6f} para stick principal. Los detalles y cuantiles completos están en `results.json`.",
        "",
        "## Muestreo y control",
        "",
        f"- {summary['design']['n_games']} partidas escogidas sin reemplazo con semilla "
        f"{summary['design']['selection_seed']} entre las 333 partidas `val`; todas son Fox–Fox.",
        f"- Se recorrieron {summary['design']['frames_processed']:,} frames y se evaluó una ancla cada "
        f"{summary['design']['anchor_stride']} frames tras {summary['design']['warmup']} frames de calentamiento.",
        "- CPU WSL, dos hilos, CUDA oculto y comprobado como no disponible para el proceso.",
        "- Antes de cada par se clonó y verificó la igualdad exacta de la caché KV histórica. Una guarda estructural "
        "comprobó que no cambiara ninguna hoja salvo `p1.x` y `p1.y`; mando actual, jugadores, acciones, daño, "
        "escenario, ítems y el resto del estado permanecieron iguales.",
        "",
        "## Limitaciones",
        "",
        "- Es un diagnóstico contrafactual con información futura, no un predictor causal ni una intervención jugable.",
        "- Mide sensibilidad de una decisión offline; no mide stocks, victorias ni respuesta del rival en bucle cerrado.",
        "- Las anclas dentro de una partida están correlacionadas; por eso el intervalo remuestrea partidas, aunque "
        "ocho partidas siguen dando un intervalo exploratorio.",
        "- El adaptador A6 conserva la semántica validada de Faynt, pero el formato fuente no guarda la altura dinámica "
        "de plataformas de Fountain of Dreams ni Nana; esas limitaciones son idénticas en ambas ramas.",
        "- El efecto pertenece a Faynt-10M-Arena en Fox–Fox y no debe extrapolarse a Yoshi ni a otro checkpoint.",
        "",
    ]
    return "\n".join(lines)


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def anchor_count(n_frames: int, warmup: int, stride: int) -> int:
    last_f = n_frames - 2
    return 0 if last_f < warmup else (last_f - warmup) // stride + 1


def merge_shards(a) -> None:
    cache_root, shard_dir, out = Path(a.cache), Path(a.merge_shards), Path(a.out)
    games = select_validation_games(cache_root, a.n_games, a.selection_seed)
    shards = []
    for path in sorted(shard_dir.glob("shard_*.json")):
        with path.open(encoding="utf-8") as fh:
            shards.append(json.load(fh))
    by_game = {int(s["game_index"]): s for s in shards}
    expected = set(range(len(games)))
    if set(by_game) != expected or len(shards) != len(by_game):
        raise ValueError(f"expected one shard per game {sorted(expected)}, got {sorted(by_game)}")
    rows = []
    for gi in range(len(games)):
        shard = by_game[gi]
        design = shard["design"]
        for key, value in (("selection_seed", a.selection_seed), ("sampling_seed", a.sampling_seed),
                           ("anchor_stride", a.anchor_stride), ("warmup", a.warmup)):
            if design[key] != value:
                raise ValueError(f"shard {gi} has mismatched {key}: {design[key]} != {value}")
        expected_anchors = anchor_count(int(games[gi]["n"]), a.warmup, a.anchor_stride)
        if len(shard["rows"]) != expected_anchors:
            raise ValueError(f"shard {gi} has {len(shard['rows'])} rows, expected {expected_anchors}")
        if any(int(row["game"]) != gi for row in shard["rows"]):
            raise ValueError(f"shard {gi} contains a wrong game index")
        rows.extend(shard["rows"])
    meta = {"model": "Faynt-10M-Arena", "matchup": "Fox-Fox", "split": "val only",
            "n_games": len(games), "candidate_val_games": 333, "selection_seed": a.selection_seed,
            "sampling_seed": a.sampling_seed, "anchor_stride": a.anchor_stride, "warmup": a.warmup,
            "threads": a.threads, "device": "cpu",
            "frames_processed": sum(int(s["frames_processed"]) for s in shards),
            "elapsed_seconds": max(float(s["elapsed_seconds"]) for s in shards),
            "context_length": int(shards[0]["context_length"]),
            "execution": "resumable per-game shards; two CPU threads per shard"}
    result = summarize(rows, games, meta)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out / "results.json", json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    atomic_write_text(out / "SUMMARY.md", markdown(result))
    print(json.dumps({"n_anchors": len(rows), "greedy_change_rate": result["greedy"]["any"]["rate"],
                      "coupled_sample_change_rate": result["coupled_sample"]["any"]["rate"]}, indent=2))


def main(argv=None):
    a = parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(a.threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(a.threads))
    if a.merge_shards:
        merge_shards(a)
        return
    import torch
    import melee
    from transformers import AutoModel

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible; rerun with CUDA_VISIBLE_DEVICES='' (CPU-only diagnostic)")
    cache_root, out = Path(a.cache), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    all_games = select_validation_games(cache_root, a.n_games, a.selection_seed)
    if a.game_index is None:
        selected = list(enumerate(all_games))
    else:
        if not 0 <= a.game_index < len(all_games):
            raise ValueError(f"--game-index must be in [0, {len(all_games) - 1}]")
        if not a.rows_out:
            raise ValueError("--game-index requires --rows-out")
        selected = [(a.game_index, all_games[a.game_index])]
    games = [g for _, g in selected]
    anchor_offsets = []
    total = 0
    for game in all_games:
        anchor_offsets.append(total)
        total += anchor_count(int(game["n"]), a.warmup, a.anchor_stride)
    model = AutoModel.from_pretrained(a.model, trust_remote_code=True, local_files_only=True).eval().to("cpu")
    if next(model.parameters()).device.type != "cpu":
        raise RuntimeError("model is not on CPU")
    example = model.example_inputs(batch_size=1, sequence_length=None, device="cpu")
    tb = importlib.import_module(type(example["game_state_t"]).__module__)
    rows, frames_processed, t0 = [], 0, time.time()

    with torch.inference_mode():
        for local_gi, (gi, g) in enumerate(selected):
            path = wsl_path(g["source_dir"]) / f"{g['sha1']}.npz"
            with np.load(path) as zf:
                z = {k: zf[k] for k in zf.files}
            keep = np.asarray(z["frame_id"]) >= 0
            raw_rows = np.flatnonzero(keep)
            if len(raw_rows) != int(g["n"]):
                raise ValueError("NPZ/cache length mismatch")
            filtered = {k: np.asarray(z[k])[keep] for k in set(AD._A6_GAME_KEYS) | {"frame_id"}}
            chars = np.asarray(filtered["character"])
            if not bool((chars == 1).all()):
                raise ValueError("selected validation replay is not Fox-Fox")
            all_items = AD.a6_items_by_row(z)
            assigner, item_frames = AD.ItemAssigner(), []
            keep_set = set(map(int, raw_rows))
            for raw_i in range(len(z["frame_id"])):
                items, _ = AD.items_to_faynt(all_items[raw_i], assigner)
                if raw_i in keep_set:
                    item_frames.append(items)
            del z, all_items
            cache = model.init_cache(1, device="cpu")
            for f in range(len(raw_rows) - 1):
                frame = {k: filtered[k][f] for k in filtered}
                game = AD.a6_frame_to_game(frame, stage_external=int(g["stage"]), items=item_frames[f],
                                            randall_fn=melee.randall_position)
                batch = tensorize_game(game, tb, torch)
                assert_tree_finite(batch, torch, f"game {gi} frame {f} batch")
                current = batch.p0.controller
                encoded = model.policy.encoder(batch, current)
                if not bool(torch.isfinite(encoded).all()):
                    raise AssertionError(f"non-finite encoder output at game {gi} frame {f}")
                is_anchor = f >= a.warmup and (f - a.warmup) % a.anchor_stride == 0
                oracle_cache = clone_cache(cache) if is_anchor else None
                if is_anchor:
                    if not cache_equal(cache, oracle_cache, torch):
                        raise AssertionError("cloned historical cache differs byte-for-byte")
                    assert_valid_cache_finite(cache, torch)
                hidden, cache = model.policy.backbone.step(
                    encoded, cache, reset_mask=torch.tensor([f == 0], dtype=torch.bool))
                if not bool(torch.isfinite(hidden).all()):
                    raise AssertionError(f"non-finite backbone hidden at game {gi} frame {f}")
                if is_anchor:
                    op = game.p1._replace(x=np.float32(filtered["pos_x"][f + 1, 1]),
                                          y=np.float32(filtered["pos_y"][f + 1, 1]))
                    oracle_game = game._replace(p1=op)
                    oracle_batch = tensorize_game(oracle_game, tb, torch)
                    assert_only_xy_changed(batch, oracle_batch, torch)
                    oracle_encoded = model.policy.encoder(oracle_batch, current)
                    oracle_hidden, _ = model.policy.backbone.step(
                        oracle_encoded, oracle_cache, reset_mask=torch.tensor([False], dtype=torch.bool))
                    base_g = model.policy.controller_head(hidden, current)
                    oracle_g = model.policy.controller_head(oracle_hidden, current)
                    local_anchor = (f - a.warmup) // a.anchor_stride
                    sample_seed = a.sampling_seed + anchor_offsets[gi] + local_anchor
                    gen_a, gen_b = torch.Generator(device="cpu"), torch.Generator(device="cpu")
                    gen_a.manual_seed(sample_seed)
                    gen_b.set_state(gen_a.get_state())
                    base_s = model.policy.controller_head.sample(hidden, current, temperature=1.0, generator=gen_a)
                    oracle_s = model.policy.controller_head.sample(oracle_hidden, current, temperature=1.0, generator=gen_b)
                    gb, go, sb, so = labels_tuple(base_g), labels_tuple(oracle_g), labels_tuple(base_s), labels_tuple(oracle_s)
                    dx = float(op.x) - float(game.p1.x)
                    dy = float(op.y) - float(game.p1.y)
                    row = {"game": gi, "abs_dx": abs(dx), "abs_dy": abs(dy), "distance": math.hypot(dx, dy),
                           "greedy_buttons_changed": int(gb[0] != go[0]),
                           "greedy_main_stick_changed": int(gb[1] != go[1]),
                           "greedy_any_changed": int(gb != go),
                           "coupled_sample_buttons_changed": int(sb[0] != so[0]),
                           "coupled_sample_main_stick_changed": int(sb[1] != so[1]),
                           "coupled_sample_any_changed": int(sb != so)}
                    for component in ("buttons", "main_stick"):
                        m = probability_metrics(base_g.logits[component], oracle_g.logits[component], torch)
                        row.update({f"{component}_{k}": v for k, v in m.items()})
                    rows.append(row)
                frames_processed += 1
            print(f"game {local_gi + 1}/{len(games)} (global {gi}): {len(raw_rows) - 1} frames", flush=True)

    meta = {"model": "Faynt-10M-Arena", "matchup": "Fox-Fox", "split": "val only",
            "n_games": len(games), "candidate_val_games": 333, "selection_seed": a.selection_seed,
            "sampling_seed": a.sampling_seed, "anchor_stride": a.anchor_stride, "warmup": a.warmup,
            "threads": a.threads, "device": "cpu", "frames_processed": frames_processed,
            "elapsed_seconds": time.time() - t0, "context_length": int(model.config.context_length)}
    if a.rows_out:
        shard = {"game_index": a.game_index, "frames_processed": frames_processed,
                 "elapsed_seconds": meta["elapsed_seconds"], "context_length": meta["context_length"],
                 "design": {k: meta[k] for k in ("selection_seed", "sampling_seed", "anchor_stride", "warmup")},
                 "rows": rows}
        atomic_write_text(Path(a.rows_out), json.dumps(shard, ensure_ascii=False, separators=(",", ":")) + "\n")
        print(json.dumps({"game_index": a.game_index, "n_anchors": len(rows),
                          "elapsed_seconds": meta["elapsed_seconds"]}, indent=2))
        return
    result = summarize(rows, games, meta)
    atomic_write_text(out / "results.json", json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    atomic_write_text(out / "SUMMARY.md", markdown(result))
    print(json.dumps({"n_anchors": len(rows), "greedy_change_rate": result["greedy"]["any"]["rate"],
                      "coupled_sample_change_rate": result["coupled_sample"]["any"]["rate"],
                      "elapsed_seconds": meta["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
