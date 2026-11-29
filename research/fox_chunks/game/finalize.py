"""Validate and package chunk smoke/main Dolphin evidence without local paths."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

STAGE_ID = {"BATTLEFIELD": 31, "FINAL_DESTINATION": 32}
CHECKPOINTS = {
    "next_control": "69e40396948595af30b66c83c301bd04cdede1d69f459077e928a0c307da2952",
    "chunk_4_8": "9685ed2b57f5f0f0493f0b6b074cb18a16bc106b95570275498bccb302f06fb5",
}
MAIN = [
    ("bf_p1", "BATTLEFIELD", 1, 43200),
    ("bf_p2", "BATTLEFIELD", 2, 43201),
    ("fd_p1", "FINAL_DESTINATION", 1, 43202),
    ("fd_p2", "FINAL_DESTINATION", 2, 43203),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def final(game, field: str, cast):
    return {str(port): cast(getattr(data.leader.post, field)[-1])
            for port, data in enumerate(game.frames.ports, 1)}


def placement_winner(game):
    ports = [int(player.port) + 1 for player in game.end.players if player.placement == 0]
    return ports[0] if len(ports) == 1 else None


def postframe_winner(stocks, percents):
    best_stock = max(stocks.values())
    ports = [port for port, value in stocks.items() if value == best_stock]
    best_percent = min(percents[port] for port in ports)
    ports = [port for port in ports if percents[port] == best_percent]
    return int(ports[0]) if len(ports) == 1 else None


def identity_clean(game, label):
    if len(game.start.players) != 2:
        raise ValueError(f"{label}: expected two players")
    for player in game.start.players:
        if int(player.character) != 2:
            raise ValueError(f"{label}: non-Fox player")
        if player.name_tag or player.netplay.name or player.netplay.code or player.netplay.suid:
            raise ValueError(f"{label}: player identity present")
    if any(player.get("names", {}) for player in game.metadata.get("players", {}).values()):
        raise ValueError(f"{label}: metadata identity present")


def expected(raw_root: Path):
    for arm in ("next_control", "chunk_4_8"):
        yield "smoke", "smoke_bf_p1", "BATTLEFIELD", 1, 43199, arm, raw_root / "smoke" / arm
    for cell, stage, port, seed in MAIN:
        for arm in ("next_control", "chunk_4_8"):
            yield "main", cell, stage, port, seed, arm, raw_root / "main" / cell / arm


def zip_info(name):
    info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    info.compress_type, info.create_system = zipfile.ZIP_DEFLATED, 3
    info.external_attr = 0o100644 << 16
    return info


def main() -> None:
    import peppi_py
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    games, sources, analysis_rows = [], [], []
    for phase, cell, stage, candidate_port, seed, arm, root in expected(args.raw_root):
        label = f"{phase}/{cell}/{arm}"
        paths = list((root / "replays").rglob("*.slp"))
        if len(paths) != 1:
            raise ValueError(f"{label}: expected one replay, got {len(paths)}")
        replay = paths[0]
        game = peppi_py.read_slippi(str(replay))
        result = json.loads((root / "result.json").read_text())
        telemetry = json.loads((root / "candidate_metrics.json").read_text())
        if not game.end or game.end.method.name not in {"GAME", "TIME"} or game.end.lras_initiator is not None:
            raise ValueError(f"{label}: incomplete/LRAS replay")
        if int(game.start.stage) != STAGE_ID[stage] or game.start.timer != 480:
            raise ValueError(f"{label}: wrong stage/timer")
        if not all(p.stocks == 4 and p.ucf.dash_back.name == "UCF" and
                   p.ucf.shield_drop.name == "UCF" for p in game.start.players):
            raise ValueError(f"{label}: wrong stocks/UCF")
        identity_clean(game, label)
        if any((result["phase"] != phase, result["arm"] != arm,
                result["opponent"] != "cpu9", result["stage"] != stage,
                int(result["candidate_port"]) != candidate_port,
                int(result["policy_seed"]) != seed,
                result["checkpoint_sha256"] != CHECKPOINTS[arm])):
            raise ValueError(f"{label}: result identity/readback differs")
        if telemetry["arm"] != arm or telemetry["checkpoint_metadata_arm"] != arm or telemetry["checkpoint_sha256"] != CHECKPOINTS[arm]:
            raise ValueError(f"{label}: telemetry identity/readback differs")
        if telemetry["nonfinite_values"] or telemetry["out_of_range_values"] or telemetry["controller_frames"] <= 0:
            raise ValueError(f"{label}: invalid controller telemetry")
        if telemetry["controller_frames"] + telemetry["none_frames"] != len(game.frames.id):
            raise ValueError(f"{label}: telemetry/replay frame count differs")
        if int(result["result"]["frames"]) != len(game.frames.id):
            raise ValueError(f"{label}: runner/replay frame count differs")
        stocks, percents = final(game, "stocks", int), final(game, "percent", float)
        recorded = {str(k): int(v) for k, v in result["result"]["stocks"].items()}
        if stocks != recorded:
            raise ValueError(f"{label}: runner/PostFrame stocks differ")
        winner = placement_winner(game)
        if winner != postframe_winner(stocks, percents):
            raise ValueError(f"{label}: placement/PostFrame winner differs")
        runner_winner = result["result"]["winner"]
        runner_winner = None if runner_winner is None else int(runner_winner)
        if runner_winner != winner:
            raise ValueError(f"{label}: runner/replay winner differs")
        lengths = Counter(map(int, telemetry["completed_lengths"]))
        member = f"fox_chunks/{phase}/{cell}/{arm}.slp"
        public = {
            "id": label, "phase": phase, "cell": cell, "arm": arm,
            "opponent": "cpu9", "stage": stage, "stage_id": STAGE_ID[stage],
            "candidate_port": candidate_port, "policy_seed": seed,
            "checkpoint_sha256": CHECKPOINTS[arm],
            "game_random_seed_replay": int(game.start.random_seed),
            "end_method": game.end.method.name, "lras_initiator": None,
            "frame_rows": len(game.frames.id), "last_frame": int(game.frames.id[-1]),
            "final_stocks": stocks, "final_percents": percents,
            "winner_port": winner, "score": 0.5 if winner is None else float(winner == candidate_port),
            "rules": {"starting_stocks": 4, "timer_seconds": 480, "ucf": True},
            "telemetry": {
                "controller_frames": telemetry["controller_frames"], "none_frames": telemetry["none_frames"],
                "nonfinite_values": 0, "out_of_range_values": 0,
                "replans": telemetry["replans"], "interruptions": telemetry["interruptions"],
                "completed_length_histogram": dict(sorted(lengths.items())),
                "event_counts": telemetry["event_counts"],
            },
            "source_sha256": {"result.json": sha(root / "result.json"),
                              "candidate_metrics.json": sha(root / "candidate_metrics.json")},
            "replay": {"member": member, "bytes": replay.stat().st_size, "sha256": sha(replay)},
        }
        games.append(public); sources.append((member, replay))
        if phase == "main":
            analysis_rows.append({"opponent": "cpu9", "phase": phase, "stage": stage,
                                  "candidate_port": candidate_port, "policy_seed": seed,
                                  "arm": "control" if arm == "next_control" else "candidate",
                                  "candidate_stocks": stocks[str(candidate_port)],
                                  "opponent_stocks": stocks[str(3 - candidate_port)],
                                  "won": winner == candidate_port})
    bundle = args.out_dir / "fox_chunks_cpu9_smoke_main.zip"
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9,
                         strict_timestamps=True) as archive:
        for member, replay in sorted(sources):
            archive.writestr(zip_info(member), replay.read_bytes(), compresslevel=9)
    (args.out_dir / "rows.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in analysis_rows))
    manifest = {
        "schema": "fox_chunks_dolphin_public_manifest.v1",
        "scope": "transport smoke plus blocked-by-design CPU9 A/B; descriptive, not a rating or common-RNG counterfactual",
        "archive": {"file": bundle.name, "bytes": bundle.stat().st_size, "sha256": sha(bundle)},
        "code_sha256": {
            "adapter.py": sha(args.repo_root / "research/fox_chunks/adapter/adapter.py"),
            "dolphin_adapter.py": sha(args.repo_root / "research/fox_chunks/adapter/dolphin_adapter.py"),
            "model.py": sha(args.repo_root / "research/fox_chunks/train/model.py"),
            "run_game.py": sha(args.repo_root / "research/fox_chunks/game/run_game.py"),
        },
        "games": sorted(games, key=lambda row: row["id"]),
        "privacy": "PASS: empty replay identity fields; archive contains Slippi files only",
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with tempfile.TemporaryDirectory(prefix="fox-chunks-verify-") as tmp:
        with zipfile.ZipFile(bundle) as archive:
            archive.extractall(tmp)
        for game in games:
            extracted = Path(tmp) / game["replay"]["member"]
            if sha(extracted) != game["replay"]["sha256"]:
                raise ValueError(f"{game['id']}: packaged replay differs")
            identity_clean(peppi_py.read_slippi(str(extracted)), game["id"])
    print(json.dumps({"games": len(games), "archive_sha256": sha(bundle)}, sort_keys=True))


if __name__ == "__main__":
    main()
