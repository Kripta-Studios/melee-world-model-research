"""Export path-free W1 action-ablation curves and pseudonymous panel IDs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def read_log(path: Path) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return ([r for r in rows if "loss" in r], [r for r in rows if "val_loss" in r])


def xy_polyline(points, key, x0, y0, width, height, ymin=None, ymax=None):
    values = [float(p[key]) for p in points]
    lo = min(values) if ymin is None else ymin
    hi = max(values) if ymax is None else ymax
    if hi <= lo:
        hi = lo + 1
    xmax = max(int(p["step"]) for p in points)
    return " ".join(f"{x0 + width * int(p['step']) / xmax:.2f},{y0 + height * (hi - float(p[key])) / (hi - lo):.2f}"
                    for p in points), lo, hi


def write_svg(path: Path, arms: dict) -> None:
    colors = {"actions": "#1769aa", "zero_actions": "#d97706"}
    train_all = [r for a in arms.values() for r in a["train"]]
    val_all = [r for a in arms.values() for r in a["validation"]]
    train_min, train_max = min(r["loss"] for r in train_all), max(r["loss"] for r in train_all)
    val_min, val_max = min(r["val_loss"] for r in val_all), max(r["val_loss"] for r in val_all)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="540" viewBox="0 0 1000 540">',
           '<rect width="1000" height="540" fill="white"/>',
           '<style>text{font-family:system-ui,sans-serif;fill:#222}.axis{stroke:#555}.grid{stroke:#ddd}.line{fill:none;stroke-width:2.5}</style>',
           '<text x="500" y="28" text-anchor="middle" font-size="18">W1-L seed 1: action conditioning ablation</text>']
    for title, key, x0, y0, ymin, ymax in (("Training objective (100-step means)", "loss", 60, 70, train_min, train_max),
                                            ("Fixed validation objective", "val_loss", 550, 70, val_min, val_max)):
        w, h = 390, 390
        out += [f'<text x="{x0+w/2}" y="{y0-14}" text-anchor="middle" font-size="15">{title}</text>',
                f'<line class="axis" x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}"/>',
                f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}"/>',
                f'<text x="{x0+w/2}" y="{y0+h+32}" text-anchor="middle" font-size="12">optimizer step</text>',
                f'<text x="{x0-10}" y="{y0+5}" text-anchor="end" font-size="11">{ymax:.3f}</text>',
                f'<text x="{x0-10}" y="{y0+h}" text-anchor="end" font-size="11">{ymin:.3f}</text>']
        for arm, data in arms.items():
            pts, _, _ = xy_polyline(data["train" if key == "loss" else "validation"], key,
                                    x0, y0, w, h, ymin, ymax)
            out.append(f'<polyline class="line" stroke="{colors[arm]}" points="{pts}"/>')
    out += ['<line x1="350" y1="500" x2="390" y2="500" stroke="#1769aa" stroke-width="3"/>',
            '<text x="400" y="504" font-size="12">actions</text>',
            '<line x1="520" y1="500" x2="560" y2="500" stroke="#d97706" stroke-width="3"/>',
            '<text x="570" y="504" font-size="12">zero actions</text>',
            '<text x="500" y="528" text-anchor="middle" font-size="11">Validation endpoint at step 4883 comes from selected checkpoint metadata.</text>',
            '</svg>']
    path.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")


def panel_ids(cache_index: Path, games_n: int, per_game: int) -> tuple[list[dict], str]:
    index = json.loads(cache_index.read_text(encoding="utf-8"))
    games = sorted((g for g in index["games"] if g["split"] == "val"), key=lambda g: g["sha1"])[:games_n]
    raw, public = [], []
    for game_rank, g in enumerate(games):
        valid = np.arange(15, int(g["n"]) - 4)
        offsets = valid[np.linspace(0, len(valid) - 1, min(per_game, len(valid)), dtype=np.int64)]
        for anchor_rank, offset in enumerate(offsets):
            raw.append({"sha1": g["sha1"], "frame_offset": int(offset)})
            for perspective in (0, 1):
                preimage = f"e1-w1-pair-panel-v1\0{g['sha1']}:{int(offset)}:{perspective}".encode()
                public.append({"id": hashlib.sha256(preimage).hexdigest()[:20], "game_rank": game_rank,
                               "anchor_rank": anchor_rank, "perspective": perspective})
    blob = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    return public, hashlib.sha256(blob).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--actions-log", type=Path, required=True)
    ap.add_argument("--zero-log", type=Path, required=True)
    ap.add_argument("--actions-checkpoint", type=Path, required=True)
    ap.add_argument("--zero-checkpoint", type=Path, required=True)
    ap.add_argument("--cache-index", type=Path, required=True)
    ap.add_argument("--fixed-panel", type=Path, required=True)
    ap.add_argument("--preexisting-result", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = (("actions", args.actions_log, args.actions_checkpoint),
              ("zero_actions", args.zero_log, args.zero_checkpoint))
    arms, checks = {}, {}
    for arm, log_path, ck_path in inputs:
        train, val = read_log(log_path)
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        endpoint = {"step": int(ck["step"]), "val_loss": float(ck["val_loss"]),
                    "source": "selected_checkpoint_metadata"}
        val = [{**r, "source": "train_log"} for r in val] + [endpoint]
        selected = min(val, key=lambda r: r["val_loss"])
        if selected["step"] != ck["step"] or selected["val_loss"] != ck["val_loss"]:
            raise ValueError(f"{arm}: checkpoint is not minimum validation point")
        arms[arm] = {"train": train, "validation": val}
        checks[arm] = {"train_log_sha256": sha(log_path), "checkpoint_sha256": sha(ck_path),
                       "checkpoint_step": ck["step"], "checkpoint_val_loss": ck["val_loss"],
                       "minimum_validation_verified": True, "n_train_points": len(train),
                       "n_validation_points": len(val)}
    panel = json.loads(args.fixed_panel.read_text(encoding="utf-8"))
    ids, raw_selection_sha = panel_ids(args.cache_index, panel["games"], panel["anchors_per_game"])
    if raw_selection_sha != panel["selection_sha256"]:
        raise ValueError("panel selection does not match fixed_panel.json")
    pre = json.loads(args.preexisting_result.read_text(encoding="utf-8"))
    base = next(r for r in pre["results"] if r["architecture"] == "prereg_base")
    trace = {"schema": "e1-w1l-action-ablation-trace-v1", "path_free": True,
             "curve_semantics": {"train": "100-step means", "validation": "fixed validation batches; final selected point from checkpoint metadata"},
             "arms": arms, "checkpoint_selection_checks": checks,
             "exploratory_preexisting_comparison": {
                 "source": "research/w1_representation/result.json", "source_sha256": sha(args.preexisting_result),
                 "run_label": base["run"], "seed": 0, "checkpoint_step": base["checkpoint_step"],
                 "checkpoint_val_loss": base["checkpoint_val_loss"],
                 "actions_delta": checks["actions"]["checkpoint_val_loss"] - base["checkpoint_val_loss"],
                 "zero_actions_delta": checks["zero_actions"]["checkpoint_val_loss"] - base["checkpoint_val_loss"],
                 "interpretation": "exploratory only: different seed, step budget, dataset extent and execution environment; not a paired estimate or gate"}}
    (args.output / "training_curves.json").write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8", newline="\n")
    with (args.output / "training_curves.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = ["arm", "series", "step", "loss", "val_loss", "pred_loss", "ar_loss", "sigreg", "dec_loss", "lr", "elapsed_s", "source"]
        wr = csv.DictWriter(fh, fieldnames=fields); wr.writeheader()
        for arm, data in arms.items():
            for series in ("train", "validation"):
                for row in data[series]:
                    wr.writerow({k: (arm if k == "arm" else series if k == "series" else row.get(k, "")) for k in fields})
    ids_doc = {"schema": "e1-w1l-fixed-panel-pseudonyms-v1", "domain": "e1-w1-pair-panel-v1",
               "raw_selection_sha256": raw_selection_sha, "cache_index_sha256": sha(args.cache_index),
               "count": len(ids), "ids": ids,
               "recalculation": "SHA256(domain + NUL + game_sha1 + ':' + frame_offset + ':' + perspective), first 20 hex; raw identifiers are intentionally omitted"}
    (args.output / "panel_ids.json").write_text(json.dumps(ids_doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_svg(args.output / "training_curves.svg", arms)
    print(json.dumps({"checks": checks, "panel_ids": len(ids), "selection_sha256": raw_selection_sha}))


if __name__ == "__main__":
    main()
