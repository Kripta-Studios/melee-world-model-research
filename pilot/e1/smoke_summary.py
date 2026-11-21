"""Resume los runs de un directorio (config + timing + probe) en una tabla markdown y un JSON pequeño.

Uso: python -X utf8 pilot/e1/smoke_summary.py $E0_DATA/e1_runs_smoke [--out evidence/E1/code_smoke/summary.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1common as E  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = []
    for d in sorted(glob.glob(os.path.join(a.root, "*", "timing.json"))):
        d = os.path.dirname(d)
        cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
        t = json.load(open(os.path.join(d, "timing.json"), encoding="utf-8"))
        ev = json.load(open(os.path.join(d, "eval_info.json"), encoding="utf-8"))
        r = dict(run=os.path.basename(d), arm=cfg["arm"], label=cfg.get("label"), n_params=cfg["n_params"],
                 n_params_trainable=cfg["n_params_trainable"], steps=t["steps"], batch=t["batch"],
                 step_ms_p50=t["step_ms_p50"], step_ms_p90=t["step_ms_p90"],
                 step_ms_mean=t["step_ms_mean_overall"], samples_per_s=t["samples_per_s_overall"],
                 flops_per_step=t["flops_per_step"], vram_train_mb=t["vram_peak_alloc_mb"],
                 vram_eval_mb=ev.get("eval_vram_peak_alloc_mb"), eval_s=ev.get("eval_seconds"),
                 total_s=t.get("total_seconds"), selected_step=t.get("selected_step"),
                 init_encoder=(cfg.get("encoder") or {}).get("init_encoder"), freeze=cfg.get("freeze_encoder"),
                 extra_steps=(cfg.get("match_flops") or {}).get("extra_steps"), precision=cfg["precision"],
                 attn=cfg["attn"], tf32=cfg["tf32"], anchor_stride=cfg["anchor_stride"],
                 n_train_games=len(cfg["train_games"]), n_val_games=len(cfg["val_games"]))
        pf = os.path.join(d, "probe.jsonl")
        if os.path.exists(pf):
            pr = [json.loads(x) for x in open(pf, encoding="utf-8")]
            r["probe"] = [dict(step=p["step"], f_H=p["H"]["f_between"], erank_H=p["H"]["erank"],
                               cos_H=p["H"]["mean_cos"], cls_H=p["H"]["cls"], f_Z=p["Z"]["f_between"],
                               erank_Z=p["Z"]["erank"], cls_Z=p["Z"]["cls"]) for p in pr]
        rows.append(r)
    print("| run | params | pasos | ms/paso p50 (p90) | ms/paso medio | muestras/s | VRAM train / eval (MB) | eval (s) | total (s) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        f = lambda x, n=0: "—" if x is None else f"{x:,.{n}f}".replace(",", " ")  # noqa: E731
        print(f"| {r['label'] or r['arm']} | {r['n_params']:,} | {r['steps']} | {f(r['step_ms_p50'], 1)} "
              f"({f(r['step_ms_p90'], 1)}) | {f(r['step_ms_mean'], 1)} | {f(r['samples_per_s'])} | "
              f"{f(r['vram_train_mb'])} / {f(r['vram_eval_mb'])} | {f(r['eval_s'], 1)} | {f(r['total_s'], 1)} |")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        E.dump_json(a.out, dict(root=a.root, runs=rows))
    return rows


if __name__ == "__main__":
    main()
