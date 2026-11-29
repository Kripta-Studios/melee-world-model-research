"""Attribute replay fairs to selector decisions, active macros and emitted inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from melee import Button as B
from melee_llm.actions import RecordingController
from melee_llm.runner import replay_states

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "pilot" / "e0"))
from parse_a6 import parse_game  # noqa: E402

from research.fox_contact.macro_curriculum.learned_ledge_fixed import FixedNairLedgePolicy
from research.fox_contact.macro_curriculum.ledge_policy import LedgeContextPolicy

A_PHYSICAL = 0x0100
FAIR_ACTION = 66


def shadow(replay: Path, port: int, weights, policy_cls):
    policy = policy_cls(port, 3 - port, weights, style=policy_cls.__name__)
    policy.setup(RecordingController())
    rows = {}
    for gs in replay_states(replay):
        decision = policy.decide(gs)
        before = policy.executor.cur.name if policy.executor.cur else None
        policy.step(gs)
        after = policy.executor.cur.name if policy.executor.cur else None
        inp = policy.executor.pad.last
        rows[int(gs.frame)] = {
            "decision": decision["action"], "macro_before": before, "macro_after": after,
            "a": B.BUTTON_A in inp.buttons, "main_x": float(inp.main[0]),
            "main_y": float(inp.main[1]), "c_x": float(inp.c[0]),
        }
    return rows


def nearest_a(indices, buttons, at, radius=4):
    for i in range(at, max(-1, at - radius) , -1):
        if buttons[i] & A_PHYSICAL:
            return i
    return None


def nearest_shadow_a(rows, frame, radius=4):
    for candidate in range(frame, frame - radius - 1, -1):
        if rows.get(candidate, {}).get("a"):
            return candidate
    return None


def analyze(replay: Path, port: int, weights):
    arr, meta = parse_game(str(replay))
    col = list(meta["ports"]).index(port - 1)
    frames = arr["frame_id"].astype(int)
    action = arr["action"][:, col].astype(int)
    fair = np.flatnonzero((action == FAIR_ACTION) & np.r_[True, action[:-1] != FAIR_ACTION])
    actual_buttons = arr["buttons_phys"][:, col].astype(int)
    original = shadow(replay, port, weights, LedgeContextPolicy)
    fixed = shadow(replay, port, weights, FixedNairLedgePolicy)
    events = []
    for at in fair:
        press = nearest_a(frames, actual_buttons, int(at))
        frame = int(frames[press]) if press is not None else None
        shadow_frame = nearest_shadow_a(original, frame) if frame is not None else None
        fixed_frame = nearest_shadow_a(fixed, frame) if frame is not None else None
        old = original.get(shadow_frame, {})
        new = fixed.get(fixed_frame, {})
        joy = float(arr["joy_x"][press, col]) if press is not None else None
        facing = float(arr["facing"][press, col]) if press is not None else None
        forward = None if joy is None else joy * (1 if facing > 0 else -1)
        events.append({
            "fair_frame": int(frames[at]), "a_frame": frame,
            "original_shadow_a_frame": shadow_frame, "fixed_shadow_a_frame": fixed_frame,
            "actual_main_x": joy, "actual_forward_axis": forward,
            "actual_c_x_raw": int(arr["raw_cx"][press, col]) if press is not None else None,
            "original_shadow": old, "fixed_shadow": new,
            "attributed_to_named_nair": old.get("macro_after") == "nair" and old.get("a"),
            "original_command_matches_actual": bool(old.get("a") and forward is not None and forward >= .8
                                                    and abs(old.get("main_x", .5) - (.5 + joy / 2)) < .06),
            "fixed_neutralizes_only_attack_axis": bool(new.get("a") and abs(new.get("main_x", 0) - .5) < 1e-9
                                                        and old.get("macro_after") == new.get("macro_after") == "nair"),
        })
    return {
        "replay_sha256": hashlib.sha256(replay.read_bytes()).hexdigest(),
        "candidate_port": port, "fair_starts": len(events), "events": events,
        "counts": {
            "named_nair_attribution": sum(e["attributed_to_named_nair"] for e in events),
            "original_command_matches_actual": sum(e["original_command_matches_actual"] for e in events),
            "fixed_neutral_attack_axis": sum(e["fixed_neutralizes_only_attack_axis"] for e in events),
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifests", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    weights = json.loads(Path(__file__).with_name("result.json").read_bytes())["incumbent_weights"]
    results = []
    with TemporaryDirectory() as td:
        temp = Path(td) / "game.slp"
        for manifest in args.manifests:
            batch = json.loads(manifest.read_bytes())
            with ZipFile(manifest.parent / batch["archive"]["file"]) as archive:
                for game in batch["games"]:
                    raw = archive.read(game["replay"]["member"])
                    if hashlib.sha256(raw).hexdigest() != game["replay"]["sha256"]:
                        raise ValueError(f"replay hash mismatch: {game['id']}")
                    temp.write_bytes(raw)
                    row = analyze(temp, int(game["candidate_port"]), weights)
                    row["id"] = game["id"]
                    results.append(row)
    payload = {
        "schema": "fox_contact_fair_trace.v1",
        "intervention": "neutral main stick only on the named-nair A frame",
        "results": results,
        "totals": {key: sum(r["counts"][key] for r in results)
                   for key in ("named_nair_attribution", "original_command_matches_actual",
                               "fixed_neutral_attack_axis")},
    }
    payload["totals"]["fair_starts"] = sum(r["fair_starts"] for r in results)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload["totals"], sort_keys=True))


if __name__ == "__main__":
    main()
