"""Suelos triviales de E1: el código de E0 (`floors.fit` / `floors.evaluate`) sin cambios, sobre la caché de E1
(split A6-split-v1-E1), con el protocolo de E1 (horizontes + {6,12,18}, anclas con historia 16; ver e1common).

Se ajustan en train y se miden en val. La evaluación final solo admite el test independiente con sello de cohorte,
manifiesto de integridad de caché y checkpoints congelados; el test A6 anterior está retirado.

Uso: python -X utf8 pilot/e1/floors_e1.py --cache $E0_DATA/cache/e1_v1_trval [--name floors]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1common as E  # noqa: E402
import data as DT  # noqa: E402

import common as C  # noqa: E402
import evaluate as EV  # noqa: E402
import floors as FL  # noqa: E402
import metrics as M  # noqa: E402


def main(argv=None, excluded_eval_sha1s=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--name", default="floors")
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--max-train-games", type=int, default=0)
    ap.add_argument("--max-val-games", type=int, default=0)
    ap.add_argument("--eval-split", default="val", choices=["val", "test"])
    ap.add_argument("--anchor-stride", type=int, default=4,
                    help="paso entre anclas de evaluación (preregistro: 4; debe coincidir con los modelos)")
    ap.add_argument("--allow-test", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--frozen-checkpoint", action="append", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--independent-test-seal", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--cache-integrity", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--opening-record", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    t0 = time.time()
    E.set_anchor_stride(a.anchor_stride)
    splits = ("train", a.eval_split)
    if a.eval_split == "test" and not a.allow_test:
        raise E.TestSplitAccess("evaluar suelos en test exige --allow-test (final_eval.py)")
    if a.eval_split == "test":
        if not a.frozen_checkpoint or not a.independent_test_seal or not a.opening_record:
            raise E.TestSplitAccess("evaluar suelos exige checkpoints y test independiente sellados")
        E.verify_frozen_checkpoints(a.frozen_checkpoint)
    arrs, games = DT.load_cache(a.cache, allow_test=a.allow_test, context=f"floors_e1:{a.eval_split}",
                                splits=splits, max_games=dict(train=a.max_train_games, val=a.max_val_games),
                                independent_test_seal=a.independent_test_seal, cache_integrity=a.cache_integrity,
                                opening_record=a.opening_record)
    run_dir = a.run_dir or E.make_run_dir(a.name, a.runs_root)
    os.makedirs(run_dir, exist_ok=True)
    voc = json.load(open(os.path.join(a.cache, "vocab.json"), encoding="utf-8"))
    shutil.copy(os.path.join(a.cache, "vocab.json"), os.path.join(run_dir, "vocab.json"))
    V = FL.Vocab(voc)
    # floors.evaluate mide en las partidas con split == "val": en la evaluación final se le pasan las de test con
    # esa etiqueta (copia local; el índice no cambia).
    g_fit = [g for g in games if g["split"] == "train"]
    g_ev = [dict(g, split="val", split_orig=g["split"]) for g in games if g["split"] == a.eval_split]
    excluded_eval_sha1s = set(excluded_eval_sha1s or ())
    g_ev = [g for g in g_ev if g["sha1"] not in excluded_eval_sha1s]
    # desglose comprometido / de decisión (E0c): se añade a las máscaras de E0 sin tocar su código
    cf = ("action", "action_frame", "airborne", "hitlag_left", "hitstun_left")
    commit = EV.CommitTable([{k: arrs[k][g["start"]:g["start"] + g["n"]] for k in cf} for g in g_fit], E.H_DYN)
    _orig_masks = C.event_masks

    def masks_with_commit(v, p, f, h):
        m = _orig_masks(v, p, f, h)
        m.update(commit.masks(v, p, f, h, m["event"]))
        return m
    C.event_masks = masks_with_commit
    FL.PER_GAME_SUBSETS = set(FL.PER_GAME_SUBSETS) | {"committed", "decision", "event_committed", "event_decision"}
    st = FL.fit(arrs, g_fit + g_ev, V)
    acc, pg = M.Acc(), M.Acc()
    FL.evaluate(arrs, g_fit + g_ev, V, st, acc, pg)
    C.event_masks = _orig_masks
    E.write_metric_rows(run_dir, acc, pg, FL.kind_of, prefix="floors")
    side = dict(act_stay={h: st["act_stay"][h][0] / st["act_stay"][h][1] for h in E.H_DYN},
                n_train_games=len(g_fit), n_eval_games=len(g_ev), eval_split=a.eval_split,
                excluded_eval_games=sorted(excluded_eval_sha1s),
                eval_games=[g["sha1"] for g in g_ev],
                n_eval_anchors_per_port=int(sum(len(E.anchors(g["n"])) for g in g_ev)),
                protocol=E.PROTOCOL, seconds=round(time.time() - t0, 1), peak_rss_mb=round(E.peak_rss_mb(), 1),
                cache=a.cache, env=E.env_info())
    E.dump_json(os.path.join(run_dir, "floors_side.json"), side)
    print(json.dumps(dict(run_dir=run_dir, **{k: side[k] for k in ("n_train_games", "n_eval_games", "seconds")})))
    return run_dir


if __name__ == "__main__":
    main()
