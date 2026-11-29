"""Small fixed observable validation panel for paired W1-L checkpoints.

This is diagnostic, not a gameplay evaluation. It uses oracle transition controls
for the conditioned arm and reports only decoded next-block observables.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data as DT
import e1common as E
import models as MD
import train as TR


def file_sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def load_model(path: Path, vocab: dict):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = argparse.Namespace(**ck["config"])
    a.device = "cpu"
    V = DT.Vocab(vocab, device="cpu")
    z, one = torch.zeros(12), torch.ones(12)
    model = TR.build_model(a, V, z, one, one, torch.ones(len(a.offsets), 12))
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return ck, a, V, model


def fixed_panel(block: DT.Block, per_game: int) -> tuple[np.ndarray, list[dict]]:
    anchors, records = [], []
    for g in sorted(block.games, key=lambda x: x["sha1"]):
        valid = np.arange(g["lstart"] + 15, g["lstart"] + g["n"] - 4)
        take = valid[np.linspace(0, len(valid) - 1, min(per_game, len(valid)), dtype=np.int64)]
        anchors.extend(take.tolist())
        records.extend({"sha1": g["sha1"], "frame_offset": int(x - g["lstart"])} for x in take)
    return np.asarray(anchors, np.int64), records


@torch.no_grad()
def evaluate(model, V, block, anchors, batch: int) -> dict:
    sums = dict(action_nll=0.0, action_correct=0, pos_abs=0.0, pos_sq=0.0)
    n_players = 0
    mu, sd = model.enc.feat.mu.cpu(), model.enc.feat.sd.cpu()
    for start in range(0, len(anchors), batch):
        ix0 = torch.as_tensor(anchors[start:start + batch])
        for perspective in (0, 1):
            ix = ix0
            sp = torch.full((len(ix),), perspective, dtype=torch.long)
            rows = DT.persp(DT.gather(block.R, ix, -15, 5), sp)
            blocks = rows.reshape(len(ix), 5, 4, 2, -1)
            acts = MD.ctrl_raw_vis(blocks)
            tacts = acts[:, 1:]
            _, z = model.enc(blocks, block.stage[ix])
            pred = model.rollout(z[:, :4], tacts, 1)[:, 0]
            parts = model.decode(pred)
            target = blocks[:, 4, -1]
            ya = V.act(target[..., E.I_ACT]).clamp(max=model.n_act - 1)
            logits = parts[0].float()
            sums["action_nll"] += float(F.cross_entropy(logits.reshape(-1, model.n_act), ya.reshape(-1),
                                                          reduction="sum"))
            sums["action_correct"] += int((logits.argmax(-1) == ya).sum())
            pos = parts[-1][..., :2].float() * sd[:2] + mu[:2]
            err = pos - target[..., :2]
            sums["pos_abs"] += float(err.abs().sum())
            sums["pos_sq"] += float(err.square().sum())
            n_players += len(ix) * 2
    return {"n_player_predictions": n_players,
            "action_nll": sums["action_nll"] / n_players,
            "action_accuracy": sums["action_correct"] / n_players,
            "position_mae": sums["pos_abs"] / (n_players * 2),
            "position_rmse": (sums["pos_sq"] / (n_players * 2)) ** 0.5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--actions", type=Path, required=True)
    ap.add_argument("--zero-actions", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--per-game", type=int, default=32)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    with (args.cache / "vocab.json").open(encoding="utf-8") as fh:
        vocab = json.load(fh)
    arrs, games = DT.load_cache(str(args.cache), splits=("val",), max_games={"val": args.games},
                                context="w1_pair_fixed_observable_panel")
    block = DT.Block(arrs, games, device="cpu")
    anchors, selection = fixed_panel(block, args.per_game)
    selection_blob = json.dumps(selection, sort_keys=True, separators=(",", ":")).encode()
    result = {"schema": "e1-w1l-action-ablation-fixed-panel-v1",
              "interpretation": "diagnostic decoded observables; not gameplay performance",
              "horizon_frames": 4, "regime": "I_full", "future_controls": "oracle",
              "games": args.games, "anchors_per_game": args.per_game,
              "perspectives_per_anchor": 2, "selection_sha256": hashlib.sha256(selection_blob).hexdigest(),
              "cache_index_sha256": file_sha(args.cache / "index.json"), "arms": {}}
    configs = []
    for name, path in (("actions", args.actions), ("zero_actions", args.zero_actions)):
        ck, cfg, V, model = load_model(path, vocab)
        result["arms"][name] = {"checkpoint_sha256": file_sha(path), "selected_step": ck.get("step"),
                                "selected_val_loss": ck.get("val_loss"),
                                "w1l_no_actions": bool(cfg.w1l_no_actions),
                                "n_parameters": sum(p.numel() for p in model.parameters()),
                                **evaluate(model, V, block, anchors, args.batch)}
        configs.append(ck["config"])
    ignore = {"name", "run_dir", "w1l_no_actions", "env"}
    result["config_differences_excluding_provenance"] = {
        k: [configs[0].get(k), configs[1].get(k)] for k in sorted(set(configs[0]) | set(configs[1]))
        if k not in ignore and configs[0].get(k) != configs[1].get(k)}
    result["allowed_differences"] = {k: [configs[0].get(k), configs[1].get(k)]
                                      for k in ("name", "w1l_no_actions")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
