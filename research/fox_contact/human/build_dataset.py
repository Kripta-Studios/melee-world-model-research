"""Extract deterministic in-range examples from authorised train/val replay rows.

The input is the stock own-Fox dataset. Selection is by complete replay name,
never by individual frame. Validation rows retain their upstream val flag.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    from .contact_policy import FEATURE_NAMES, MACROS, OUTCOMES
except ImportError:  # direct script execution
    from contact_policy import FEATURE_NAMES, MACROS, OUTCOMES

PLAYER = np.dtype([("pos", "<f4", 2), ("vel", "<f2", 5), ("percent", "<f2"),
                   ("shield", "<f2"), ("state_age", "<f2"), ("hitstun", "<f2"),
                   ("action", "<u2"), ("hitlag", "u1"), ("stocks", "u1"),
                   ("jumps", "u1"), ("facing", "i1"), ("airborne", "u1"),
                   ("invuln", "u1")])
PAD = np.dtype([("stick", "i1", 2), ("cstick", "i1", 2),
                ("trigger", "u1", 2), ("buttons", "<u2")])
FRAME = np.dtype([("me", PLAYER), ("opp", PLAYER), ("me_pad", PAD), ("opp_pad", PAD)])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def select_rows(games: dict, is_val: bool, replay_count: int) -> np.ndarray:
    mask = games["val"].astype(bool) == is_val
    names = np.unique(games["replay"][mask].astype(str))
    chosen = set(sorted(names)[:replay_count])
    rows = np.array([i for i, n in enumerate(games["replay"].astype(str))
                     if n in chosen and bool(games["val"][i]) == is_val], dtype=np.int64)
    if len(chosen) != replay_count or len(rows) != 2 * replay_count:
        raise ValueError("expected exactly two perspectives per selected replay")
    return rows


def one_game(frames: np.ndarray, stride: int, max_range: float, horizon: int):
    n = len(frames) - horizon - 1
    if n <= 1:
        return None
    me, op, pad = frames["me"][:n], frames["opp"][:n], frames["me_pad"][:n]
    dx = op["pos"][:, 0] - me["pos"][:, 0]
    dy = op["pos"][:, 1] - me["pos"][:, 1]
    dist = np.hypot(dx, dy)
    ix = np.flatnonzero((dist <= max_range) & (me["stocks"] > 0) & (op["stocks"] > 0))[::stride]
    if not len(ix):
        return None
    toward = np.where(dx[ix] >= 0, 1.0, -1.0).astype(np.float32)
    p = pad[ix]
    age = np.ones(n, np.float32)
    for j in range(1, n):
        age[j] = age[j - 1] + 1 if pad[j].tobytes() == pad[j - 1].tobytes() else 0
    vme, vop = me["vel"][ix].astype(np.float32), op["vel"][ix].astype(np.float32)
    btn = p["buttons"]
    x = np.column_stack([
        dx[ix] / 40, dy[ix] / 25, dist[ix] / 50, toward,
        vme[:, 0] / 5, vme[:, 1] / 5, vme[:, 2] / 5, vme[:, 3] / 10, vme[:, 4] / 10,
        vop[:, 0] / 5, vop[:, 1] / 5, vop[:, 2] / 5, vop[:, 3] / 10, vop[:, 4] / 10,
        me["percent"][ix] / 150, op["percent"][ix] / 150, me["shield"][ix] / 60,
        op["shield"][ix] / 60, me["state_age"][ix] / 60, op["state_age"][ix] / 60,
        me["hitstun"][ix] / 60, op["hitstun"][ix] / 60, me["hitlag"][ix] / 10,
        op["hitlag"][ix] / 10, me["stocks"][ix] / 4, op["stocks"][ix] / 4,
        me["jumps"][ix] / 2, op["jumps"][ix] / 2,
        (me["facing"][ix] * toward > 0), (op["facing"][ix] * toward < 0),
        me["airborne"][ix], op["airborne"][ix], me["invuln"][ix] / 2, op["invuln"][ix] / 2,
        p["stick"][:, 0] * toward / 80, p["stick"][:, 1] / 80,
        np.hypot(p["cstick"][:, 0], p["cstick"][:, 1]) > 40,
        p["trigger"].max(1) / 140, (btn & 0x100) != 0, (btn & 0x200) != 0,
        (btn & 0xC00) != 0, (btn & 0x60) != 0, (btn & 0x10) != 0, age[ix] / 30,
    ]).astype(np.float32)
    assert x.shape[1] == len(FEATURE_NAMES)

    def macro_label(q):
        qb = q["buttons"]
        out = np.zeros(len(q), np.int64)
        sx_toward = q["stick"][:, 0] * toward
        out[sx_toward > 32] = MACROS.index("APPROACH")
        out[sx_toward < -32] = MACROS.index("RETREAT")
        out[(qb & 0xC00) != 0] = MACROS.index("JUMP")
        out[(qb & 0x60) != 0] = MACROS.index("SHIELD")
        out[(qb & 0x200) != 0] = MACROS.index("SPECIAL")
        out[((qb & 0x100) != 0) | (np.hypot(q["cstick"][:, 0], q["cstick"][:, 1]) > 40)] = MACROS.index("ATTACK")
        out[(qb & 0x10) != 0] = MACROS.index("GRAB")
        return out

    nxt = frames["me_pad"][ix + 1]
    y = macro_label(nxt)
    previous_macro = macro_label(p)

    future_damage = np.array([float(frames["opp"][j+1:j+horizon+1]["percent"].max())
                              - float(frames["opp"][j]["percent"]) for j in ix])
    attack = (y == MACROS.index("ATTACK")) | (y == MACROS.index("SPECIAL")) | (y == MACROS.index("GRAB"))
    outcome = np.full(len(ix), OUTCOMES.index("NO_TOUCH"), np.int64)
    outcome[attack & (future_damage <= 0)] = OUTCOMES.index("WHIFF")
    outcome[future_damage > 0] = OUTCOMES.index("TOUCH")
    outcome[(future_damage > 0) & (op["hitstun"][ix] > 0)] = OUTCOMES.index("PUNISH_CONTEXT")
    changed = np.array([nxt[k].tobytes() != p[k].tobytes() for k in range(len(ix))], np.uint8)
    return x, y, outcome, changed, previous_macro


def extract(frames, games, rows, stride, max_range, horizon, cap_per_class, seed):
    chunks = []
    for row in rows:
        off, length = int(games["offset"][row]), int(games["length"][row])
        got = one_game(np.asarray(frames[off:off+length]), stride, max_range, horizon)
        if got is not None:
            chunks.append(got)
    arrays = [np.concatenate([c[i] for c in chunks]) for i in range(5)]
    rng = np.random.default_rng(seed)
    keep = []
    for cls in range(len(MACROS)):
        ids = np.flatnonzero(arrays[1] == cls)
        if len(ids) > cap_per_class:
            ids = rng.choice(ids, cap_per_class, replace=False)
        keep.append(ids)
    keep = np.sort(np.concatenate(keep))
    return [a[keep] for a in arrays]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--train-games", type=int, default=256)
    ap.add_argument("--val-games", type=int, default=64)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-range", type=float, default=45.0)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--cap-per-class", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()
    meta = json.loads((args.dataset / "meta.json").read_text())
    if meta.get("contains_test") is not False:
        raise SystemExit("refusing dataset without explicit contains_test=false")
    games = dict(np.load(args.dataset / "games.npz"))
    frames = np.memmap(args.dataset / "frames.bin", FRAME, mode="r")
    tr = select_rows(games, False, args.train_games)
    va = select_rows(games, True, args.val_games)
    train = extract(frames, games, tr, args.stride, args.max_range, args.horizon,
                    args.cap_per_class, args.seed)
    val = extract(frames, games, va, args.stride, args.max_range, args.horizon,
                  args.cap_per_class, args.seed + 1)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "contact_samples.npz",
                        train_x=train[0], train_macro=train[1], train_outcome=train[2], train_changed=train[3],
                        train_previous_macro=train[4], val_x=val[0], val_macro=val[1],
                        val_outcome=val[2], val_changed=val[3], val_previous_macro=val[4])
    manifest = {"schema": "fox-contact-human-data-v1", "contains_test": False,
                "source_meta_sha256": sha256(args.dataset / "meta.json"),
                "source_games_sha256": sha256(args.dataset / "games.npz"),
                "selection": {"train_replays": args.train_games, "val_replays": args.val_games,
                              "policy": "lexicographically first unique replay IDs in each canonical split",
                              "both_perspectives": True},
                "extract": {"stride": args.stride, "max_range": args.max_range,
                            "outcome_horizon": args.horizon, "cap_per_macro_class": args.cap_per_class,
                            "seed": args.seed},
                "samples": {"train": len(train[0]), "val": len(val[0])},
                "train_macro_counts": dict(zip(MACROS, np.bincount(train[1], minlength=len(MACROS)).tolist())),
                "val_macro_counts": dict(zip(MACROS, np.bincount(val[1], minlength=len(MACROS)).tolist())),
                "train_outcome_counts": dict(zip(OUTCOMES, np.bincount(train[2], minlength=len(OUTCOMES)).tolist())),
                "val_outcome_counts": dict(zip(OUTCOMES, np.bincount(val[2], minlength=len(OUTCOMES)).tolist()))}
    (args.out / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
