#!/usr/bin/env python3
"""Diagnostic-only exchange analysis of authorized bot-vs-bot replays.

No controller action is exported as a training label.  The output contains
aggregate observed attack IDs, distances, reaction windows and stock conversion
counts, grouped by exact trajectory, stage and candidate port.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "pilot" / "e0"))
from parse_a6 import parse_game  # noqa: E402

ATTACK_NAMES = {
    2: "jab1", 3: "jab2", 4: "jab3", 5: "rapid_jab", 6: "dash_attack",
    7: "ftilt", 8: "utilt", 9: "dtilt", 10: "fsmash", 11: "usmash",
    12: "dsmash", 13: "nair", 14: "fair", 15: "bair", 16: "uair",
    17: "dair", 18: "neutral_special", 19: "side_special", 20: "up_special",
    21: "down_special", 22: "getup_attack", 23: "pummel", 24: "fthrow",
    25: "bthrow", 26: "uthrow", 27: "dthrow", 28: "ledge_attack_slow",
    29: "ledge_attack_fast",
}
EPS = 1e-4


def sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def attack_label(attack_id: int, projectile: bool) -> str:
    return "laser_projectile" if projectile else ATTACK_NAMES.get(attack_id, f"attack_id_{attack_id}")


def winner_port(meta: dict) -> int | None:
    ports = [int(x["port"][1:]) for x in meta["placements"] if int(x["placement"]) == 0]
    return ports[0] if len(ports) == 1 else None


def candidate_damage_events(arr: dict[str, np.ndarray], candidate: int) -> list[dict]:
    victim = 1 - candidate
    delta = np.diff(arr["percent"].astype(float), axis=0, prepend=arr["percent"][:1])
    stock_same = np.r_[False, arr["stocks"][1:, victim] == arr["stocks"][:-1, victim]]
    positive = (delta[:, victim] > EPS) & stock_same
    starts = np.flatnonzero(positive & ~np.r_[False, positive[:-1]])
    out = []
    for at in starts:
        end = int(at)
        while end + 1 < len(arr["frame_id"]) and positive[end + 1]:
            end += 1
        projectile = bool(float(arr["hitstun_left"][at, victim]) <= EPS)
        attack_id = 18 if projectile else int(arr["last_attack_landed"][at, candidate])
        distance = float(np.hypot(arr["pos_x"][at, 0] - arr["pos_x"][at, 1],
                                  arr["pos_y"][at, 0] - arr["pos_y"][at, 1]))
        # Rival reaction is observational: first non-hitstun action in 60 frames.
        reaction = None
        for j in range(end + 1, min(len(arr["frame_id"]), end + 61)):
            if float(arr["hitstun_left"][j, victim]) <= EPS:
                reaction = {"latency": int(j - at), "action_id": int(arr["action"][j, victim]),
                            "distance": float(np.hypot(arr["pos_x"][j, 0] - arr["pos_x"][j, 1],
                                                       arr["pos_y"][j, 0] - arr["pos_y"][j, 1]))}
                break
        out.append({"at": int(at), "end": end, "frame": int(arr["frame_id"][at]),
                    "damage": float(delta[at:end + 1, victim].sum()),
                    "distance": distance, "projectile": projectile, "attack_id": attack_id,
                    "attack": attack_label(attack_id, projectile), "reaction": reaction})
    return out


def openings_and_conversions(arr: dict[str, np.ndarray], candidate: int) -> tuple[list[dict], list[dict]]:
    events = candidate_damage_events(arr, candidate)
    all_damage = np.any(np.diff(arr["percent"].astype(float), axis=0, prepend=arr["percent"][:1]) > EPS, axis=1)
    stock_change = np.any(np.diff(arr["stocks"].astype(int), axis=0, prepend=arr["stocks"][:1]) < 0, axis=1)
    reset_points = np.flatnonzero(all_damage | stock_change)
    openings = []
    for event in events:
        prior = reset_points[reset_points < event["at"]]
        prior_at = int(prior[-1]) if len(prior) else 0
        if event["at"] - prior_at >= 90 or stock_change[prior_at]:
            openings.append({**event, "neutral_gap": int(event["at"] - prior_at)})

    victim = 1 - candidate
    losses = np.flatnonzero(np.diff(arr["stocks"][:, victim].astype(int), prepend=int(arr["stocks"][0, victim])) < 0)
    conversions = []
    for loss in losses:
        previous_loss = losses[losses < loss]
        stock_start = int(previous_loss[-1] + 1) if len(previous_loss) else 0
        eligible = [e for e in events if stock_start <= e["at"] <= loss]
        final = eligible[-1] if eligible else None
        opening = next((e for e in reversed(openings) if stock_start <= e["at"] <= loss), None)
        conversions.append({"loss_frame": int(arr["frame_id"][loss]),
                            "window_from_opening": None if opening is None else int(loss - opening["at"]),
                            "opening_attack": None if opening is None else opening["attack"],
                            "opening_projectile": None if opening is None else opening["projectile"],
                            "final_attack": None if final is None else final["attack"],
                            "final_attack_id": None if final is None else final["attack_id"],
                            "final_distance": None if final is None else final["distance"],
                            "recorded_candidate_damage": bool(eligible)})
    return openings, conversions


def summarize_game(raw: bytes, expected_sha: str, game_id: str, candidate_port: int,
                   stage: str, trajectory: str, cohort: str, tmp: Path) -> dict:
    if sha_bytes(raw) != expected_sha:
        raise ValueError(f"hash mismatch: {game_id}")
    path = tmp / f"{cohort}_{game_id}.slp"
    path.write_bytes(raw)
    arr, meta = parse_game(str(path))
    candidate = list(meta["ports"]).index(candidate_port - 1)
    openings, conversions = openings_and_conversions(arr, candidate)
    return {"game_id": game_id, "cohort": cohort, "sha256": expected_sha,
            "trajectory_id": trajectory, "stage": stage, "candidate_port": candidate_port,
            "candidate_won": winner_port(meta) == candidate_port, "frames": len(arr["frame_id"]),
            "openings": openings, "faynt_stock_losses": conversions,
            "final_stocks": [int(x) for x in arr["stocks"][-1]],
            "final_percents": [float(x) for x in arr["percent"][-1]]}


def compact(counter: Counter) -> dict:
    return dict(sorted(counter.items(), key=lambda x: (-x[1], str(x[0]))))


def aggregate(games: list[dict]) -> dict:
    openings = [e for g in games for e in g["openings"]]
    conversions = [e for g in games for e in g["faynt_stock_losses"]]
    distances = [e["distance"] for e in openings]
    windows = [e["window_from_opening"] for e in conversions if e["window_from_opening"] is not None]
    reactions = [e["reaction"] for e in openings if e["reaction"] is not None]
    return {"games": len(games), "wins": sum(g["candidate_won"] for g in games),
            "openings": len(openings), "stocks_taken": len(conversions),
            "opening_attacks": compact(Counter(e["attack"] for e in openings)),
            "opening_attribution": compact(Counter("laser" if e["projectile"] else "melee" for e in openings)),
            "conversion_opening_attribution": compact(Counter(
                "laser" if e["opening_projectile"] else "melee" if e["opening_projectile"] is not None else "unresolved"
                for e in conversions)),
            "conversion_opening_hitboxes": compact(Counter(e["opening_attack"] or "unresolved" for e in conversions)),
            "final_hitboxes": compact(Counter(e["final_attack"] or "unresolved" for e in conversions)),
            "opening_distance": None if not distances else {"median": float(np.median(distances)),
                "p25": float(np.quantile(distances, .25)), "p75": float(np.quantile(distances, .75))},
            "opening_to_stock_frames": None if not windows else {"median": float(np.median(windows)),
                "p25": float(np.quantile(windows, .25)), "p75": float(np.quantile(windows, .75))},
            "rival_post_hit_actions": compact(Counter(str(e["action_id"]) for e in reactions)),
            "rival_reaction_latency_median": None if not reactions else float(np.median([e["latency"] for e in reactions]))}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--duelist-replay", type=Path, required=True)
    p.add_argument("--duelist-port", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    n2 = ROOT / "research/fox_neutral2/replays"
    manifest = json.loads((n2 / "manifest.json").read_text())
    rating = json.loads((ROOT / "research/fox_neutral2/rating_plan/faynt32_rating_manifest.json").read_text())
    trajectories = {g["id"]: g["trajectory_sha256"] for g in rating["games"]}
    games = []
    with tempfile.TemporaryDirectory(prefix="arena-exchanges-") as td:
        tmp = Path(td)
        for archive in manifest["archives"]:
            if "faynt" not in archive["file"]:
                continue
            with zipfile.ZipFile(n2 / archive["file"]) as zf:
                for member in archive["members"]:
                    game_id = member["game"]
                    port = 1 if game_id.endswith("p1") else 2
                    stage = "BATTLEFIELD" if "bf" in game_id else "FINAL_DESTINATION"
                    trajectory = trajectories.get(game_id, f"published:{member['sha256']}")
                    games.append(summarize_game(zf.read(member["path"]), member["sha256"], game_id,
                                                port, stage, trajectory, "neutral2", tmp))
        duel_raw = a.duelist_replay.read_bytes()
        duel = summarize_game(duel_raw, sha_bytes(duel_raw), "duelist_v1_arena_bf",
                              a.duelist_port, "BATTLEFIELD", f"duelist:{sha_bytes(duel_raw)}",
                              "duelist", tmp)
    if len(games) != 33:
        raise ValueError(f"expected all 33 authorized neutral2/Arena replays, got {len(games)}")
    unique = list({g["trajectory_id"]: g for g in reversed(games)}.values())
    by_cell = {}
    for stage in ("BATTLEFIELD", "FINAL_DESTINATION"):
        for port in (1, 2):
            cell = [g for g in unique if g["stage"] == stage and g["candidate_port"] == port]
            by_cell[f"{stage}/P{port}"] = aggregate(cell)
    winning_unique = [g for g in unique if g["candidate_won"]]
    result = {"schema": "fox_contact_arena_exchanges.v1",
              "scope": "diagnostic only; aggregate replay evidence is not an imitation-label dataset",
              "neutral2": {"authorized_replays": len(games), "unique_trajectories": len(unique),
                           "all_replays": aggregate(games), "unique_trajectory": aggregate(unique),
                           "winning_unique_trajectory": aggregate(winning_unique), "by_stage_port_unique": by_cell},
              "duelist": {"replay_sha256": duel["sha256"], "summary": aggregate([duel]), "game": duel},
              "comparison": {"neutral2_winning_unique_stocks_taken": sum(len(g["faynt_stock_losses"]) for g in winning_unique),
                             "duelist_stocks_taken": len(duel["faynt_stock_losses"]),
                             "warning": "Duelist is one losing BF/P2 replay; descriptive, not matched inference"},
              "games": games}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(a.out), "replays": len(games), "unique": len(unique),
                      "winning_unique": len(winning_unique), "duelist": aggregate([duel])}, sort_keys=True))


if __name__ == "__main__":
    main()
