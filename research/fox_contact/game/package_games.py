"""Package a named batch of completed Dolphin games without private run paths."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import peppi_py

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.fox_chunks.game.finalize import final, identity_clean, zip_info
from research.fox_chunks.game.verify_public import winner
from research.fox_contact.replay_metrics import measure


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_game(directory, label, tmp):
    receipt_bytes = (directory / "result.json").read_bytes()
    receipt = json.loads(receipt_bytes)
    runner = receipt["result"]
    source, = (directory / "replays").rglob("*.slp")
    data = source.read_bytes()
    tmp.write_bytes(data)
    replay = peppi_py.read_slippi(str(tmp))
    identity_clean(replay, label)
    port = int(receipt["candidate_port"])
    arm = receipt.get("policy")
    opponent = receipt.get("opponent")
    if receipt["schema"] == "fox_contact_duelist_freeze.v1":
        arm = "duelist_" + receipt.get("variant", "v1")
    elif receipt["schema"] == "fox-contact-human-residual-game-freeze-v1":
        arm = "human_" + receipt["arm"]
        # This runner always requests CPU 9. Verify in the replay header below.
        opponent = "cpu9"
    elif receipt["schema"] == "arena_exchange_counter_v3_freeze.v1":
        arm = "arena_exchange_v3"
    elif receipt["schema"] == "fox_contact_macro_curriculum_dolphin_game.v1":
        if receipt["arm"] not in ("learned", "learned_ledge", "learned_ledge_fixed", "contested_ledge", "control"):
            raise ValueError(f"{label}: unknown macro curriculum arm")
        arm = "macro_curriculum_" + receipt["arm"]
        if (runner["agents"][str(port)] != "fox_contact:" + arm or
                runner["agents"][str(3 - port)] != opponent):
            raise ValueError(f"{label}: macro curriculum agents disagree with receipt")
    if opponent == "cpu:9":
        opponent = "cpu9"
    if not arm or port not in (1, 2):
        raise ValueError(f"{label}: unknown policy or port")
    replay_stage = {31: "BATTLEFIELD", 32: "FINAL_DESTINATION"}[int(replay.start.stage)]
    stage = receipt.get("stage", replay_stage)
    stage_id = {"BATTLEFIELD": 31, "FINAL_DESTINATION": 32}[stage]
    stocks = final(replay, "stocks", int)
    percents = final(replay, "percent", float)
    winning_port = winner(replay)
    if (not replay.end or replay.end.method.name not in ("GAME", "TIME") or
            replay.end.lras_initiator is not None or winning_port != runner["winner"] or
            stocks != runner["stocks"] or len(replay.frames.id) != runner["frames"] or
            any(abs(percents[k] - runner["percent"][k]) > 0.001 for k in percents) or
            int(replay.start.stage) != stage_id or replay.start.timer != 480):
        raise ValueError(f"{label}: runner disagrees with completed replay or rules")
    players = replay.start.players
    if len(players) != 2 or any(p.stocks != 4 or int(p.character) != 2 or
            p.ucf.dash_back.name != "UCF" or p.ucf.shield_drop.name != "UCF" for p in players):
        raise ValueError(f"{label}: expected four-stock Fox mirror with UCF")
    if opponent == "cpu9":
        other = next(p for p in players if int(p.port) + 1 != port)
        if other.type.name != "CPU" or other.cpu_level != 9:
            raise ValueError(f"{label}: incorrect CPU opponent")
    member = f"{label}.slp"
    row = {
        "id": label, "arm": arm, "candidate_port": port, "opponent": opponent,
        "policy_seed": receipt.get("policy_seed", receipt.get("candidate_seed", receipt.get("seed"))),
        "stage": stage, "stage_id": stage_id, "winner_port": winning_port,
        "final_stocks": stocks, "final_percents": percents, "won": winning_port == port,
        "end_method": replay.end.method.name, "last_frame": int(replay.frames.id[-1]),
        "frame_rows": len(replay.frames.id), "rules": {"timer_seconds": 480, "starting_stocks": 4},
        "result_sha256": sha(receipt_bytes),
        "replay": {"member": member, "bytes": len(data), "sha256": sha(data)},
        "measured": measure(tmp, port),
    }
    for key in ("selector_sha256", "code_sha256", "freeze_manifest_sha256",
                "teacher_sha256", "weights_sha256", "policy_sha256"):
        if receipt.get(key):
            row[key] = receipt[key]
    if receipt.get("opponent_seed") is not None:
        row["opponent_seed"] = receipt["opponent_seed"]
    return row, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cells", nargs="+", required=True, help="Relative raw cell directory names")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = []
    with TemporaryDirectory() as temp:
        work = Path(temp)
        archive = work / "games.zip"
        with ZipFile(archive, "w") as z:
            for cell in sorted(set(args.cells)):
                parts = cell.split("/")
                if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", s) for s in parts):
                    raise ValueError("Expected relative, anonymized cell names")
                label = "__".join(parts)
                row, data = read_game(args.raw.joinpath(*parts), label, work / "game.slp")
                if any(r["replay"]["sha256"] == row["replay"]["sha256"] for r in rows):
                    raise ValueError(f"{label}: duplicate replay bytes")
                rows.append(row)
                z.writestr(zip_info(row["replay"]["member"]), data)
        raw = archive.read_bytes()
        manifest = {"schema": "fox_contact_games.v1", "games": rows,
                    "archive": {"file": archive.name, "sha256": sha(raw), "bytes": len(raw)}}
        args.out.mkdir(parents=True)
        (args.out / archive.name).write_bytes(raw)
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} games, archive {sha(raw)}")


if __name__ == "__main__":
    main()
