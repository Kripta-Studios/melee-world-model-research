"""Query TacticalPolicy on public replay states plus an off-policy state grid.

Only complete upstream train replays feed training. Complete upstream validation
replays feed validation. The synthetic validation grid uses a different seed;
neither split is represented as an independent test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from research.fox_contact.game.tactical_policy import TacticalPolicy
from research.fox_contact.human.build_dataset import FRAME
from research.fox_contact.student.model import ACTIONS, SEGMENTS, feature_vector


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def state(x, y, percent, hitstun, jumps, grounded, facing):
    return {"x": float(x), "y": float(y), "percent": float(percent),
            "hitstun": float(hitstun), "jumps": int(jumps),
            "grounded": bool(grounded), "facing": bool(facing)}


def teacher_label(me, opp, frame, edge=68.0):
    def obj(p):
        return SimpleNamespace(x=p["x"], y=p["y"], percent=p["percent"],
            hitstun_frames_left=p["hitstun"], jumps_left=p["jumps"],
            on_ground=p["grounded"], facing=p["facing"])
    policy = TacticalPolicy(1, 2); policy.frames = frame
    gs = SimpleNamespace(players={1: obj(me), 2: obj(opp)}, stage=None)
    policy.act(gs)
    mode = policy.last_mode
    distance = abs(opp["x"] - me["x"])
    if mode == "ledge_safety":
        mode += "_attack" if distance < 10 else ""
    elif mode == "aerial_drift":
        mode += "_attack" if distance < 11 else ""
    if mode not in ACTIONS:
        return None
    segment = "recovery" if mode.startswith("recovery_") else (
        "contact" if mode.endswith("attack") or mode.startswith(("close_", "punish_", "dash_")) else "approach")
    return ACTIONS.index(mode), SEGMENTS.index(segment)


def replay_examples(frames, games, is_val, max_replays, stride, jitter, seed):
    names = sorted(np.unique(games["replay"][games["val"].astype(bool) == is_val].astype(str)))[:max_replays]
    rows = [i for i, n in enumerate(games["replay"].astype(str))
            if n in set(names) and bool(games["val"][i]) == is_val]
    rng = np.random.default_rng(seed); out = []
    for row in rows:
        off, length = int(games["offset"][row]), int(games["length"][row])
        f = frames[off:off+length]
        for j in range(0, length, stride):
            a, b = f[j]["me"], f[j]["opp"]
            me = state(a["pos"][0], a["pos"][1], a["percent"], a["hitstun"],
                       a["jumps"], not a["airborne"], a["facing"] > 0)
            op = state(b["pos"][0], b["pos"][1], b["percent"], b["hitstun"],
                       b["jumps"], not b["airborne"], b["facing"] > 0)
            variants = [(me, op, "replay")]
            if jitter and rng.random() < jitter:
                jm, jo = dict(me), dict(op)
                jm["x"] += rng.normal(0, 6); jm["y"] += rng.normal(0, 3)
                jo["x"] += rng.normal(0, 6); jo["y"] += rng.normal(0, 3)
                variants.append((jm, jo, "offpolicy_jitter"))
            for vm, vo, source in variants:
                label = teacher_label(vm, vo, j)
                if label is None:
                    continue
                try:
                    features = feature_vector(vm, vo, 68., j)
                except ValueError:
                    continue
                y, s = label
                out.append((features, y, s, source))
    return out, names


def grid_examples(n, seed):
    rng = np.random.default_rng(seed); out = []
    for i in range(n):
        segment = i % 3
        side = rng.choice((-1., 1.)); frame = int(rng.integers(0, 420))
        if segment == 2:  # recovery states absent or rare in on-policy replay slices
            mx = side * rng.uniform(69, 105); my = rng.uniform(-55, 8)
            ox = rng.uniform(-45, 45); oy = rng.uniform(-5, 35); grounded = False
        elif segment == 1:
            mx = rng.uniform(-55, 55); my = 0.; ox = mx + side*rng.uniform(.2, 12)
            oy = rng.uniform(-2, 8); grounded = True
        else:
            mx = rng.uniform(-50, 50); my = rng.uniform(0, 18)
            ox = np.clip(mx + side*rng.uniform(12.1, 85), -65, 65); oy = rng.uniform(0, 25)
            grounded = rng.random() < .8
        me = state(mx, my, rng.uniform(0, 140), rng.choice((0, 0, 0, 8)),
                   rng.integers(0, 3), grounded, rng.random() < .5)
        op = state(ox, oy, rng.uniform(0, 140), rng.choice((0, 0, 0, 4, 12)),
                   rng.integers(0, 3), rng.random() < .8, rng.random() < .5)
        y, s = teacher_label(me, op, frame)
        out.append((feature_vector(me, op, 68., frame), y, s, "counterfactual_grid"))
    return out


def pack(rows):
    return (np.stack([r[0] for r in rows]), np.array([r[1] for r in rows], np.int64),
            np.array([r[2] for r in rows], np.int64), np.array([r[3] for r in rows]))


def main():
    p=argparse.ArgumentParser(); p.add_argument("dataset",type=Path); p.add_argument("out",type=Path)
    p.add_argument("--train-replays",type=int,default=96); p.add_argument("--val-replays",type=int,default=24)
    p.add_argument("--stride",type=int,default=20); p.add_argument("--train-grid",type=int,default=60000)
    p.add_argument("--val-grid",type=int,default=12000); p.add_argument("--seed",type=int,default=20261129)
    a=p.parse_args(); meta=json.loads((a.dataset/"meta.json").read_text())
    if meta.get("contains_test") is not False: raise SystemExit("dataset must explicitly exclude test")
    games=dict(np.load(a.dataset/"games.npz",allow_pickle=False)); frames=np.memmap(a.dataset/"frames.bin",FRAME,"r")
    tr,trn=replay_examples(frames,games,False,a.train_replays,a.stride,.35,a.seed)
    va,van=replay_examples(frames,games,True,a.val_replays,a.stride,0.,a.seed+1)
    tr += grid_examples(a.train_grid,a.seed+2); va += grid_examples(a.val_grid,a.seed+3)
    tx,ty,ts,tso=pack(tr); vx,vy,vs,vso=pack(va); a.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out/"student_samples.npz",train_x=tx,train_action=ty,train_segment=ts,
        train_source=tso,val_x=vx,val_action=vy,val_segment=vs,val_source=vso)
    manifest={"schema":"fox-contact-student-data-v1","contains_test":False,
      "teacher":"research.fox_contact.game.tactical_policy.TacticalPolicy",
      "teacher_source_sha256":sha256(Path(__file__).parents[1]/"game"/"tactical_policy.py"),
      "teacher_policy":"queried separately at every state; no teacher weights reused",
      "source_games_sha256":sha256(a.dataset/"games.npz"),"train_replays":trn,"validation_replays":van,
      "split_integrity":"complete upstream replay IDs; disjoint train/val; validation is not an independent test",
      "off_policy":{"train_grid":a.train_grid,"validation_grid":a.val_grid,"replay_jitter_probability":.35},
      "samples":{"train":len(tx),"validation":len(vx)},
      "train_actions":dict(zip(ACTIONS,np.bincount(ty,minlength=len(ACTIONS)).tolist())),
      "train_segments":dict(zip(SEGMENTS,np.bincount(ts,minlength=len(SEGMENTS)).tolist()))}
    (a.out/"data_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))
if __name__=="__main__": main()
