"""Run one preregistered own-Fox Dolphin cell with isolated evidence."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import melee

from melee_llm.bots import MeleeBot
from melee_llm.paths import DATA, ROOT, VENDOR
from melee_llm.players import make
from melee_llm.runner import play
from melee_llm.util import exit_on_term


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iso", required=True)
    ap.add_argument("--prereg", type=Path, required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--run", required=True, help="name under melee-llm/data/train/runs")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--checkpoint-sha256", required=True)
    ap.add_argument("--bot-python", type=Path,
                    default=VENDOR / "Faynt-Tournament/.venv/bin/python",
                    help="Python with torch+melee for the upstream MeleeBot subprocess")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    prereg = json.loads(args.prereg.read_text())
    cells = {c["id"]: c for c in prereg["cells"]}
    if args.cell not in cells:
        raise ValueError(f"unknown cell {args.cell!r}")
    cell = cells[args.cell]
    if digest(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("checkpoint changed after preflight")
    effective_checkpoint = DATA / "train" / "runs" / args.run / "last.pt"
    if not effective_checkpoint.exists():
        raise ValueError(f"runtime checkpoint is absent: {effective_checkpoint}")
    if not effective_checkpoint.samefile(args.checkpoint):
        raise ValueError(f"runtime would load {effective_checkpoint.resolve()}, not {args.checkpoint.resolve()}")
    effective_sha = digest(effective_checkpoint)
    if effective_sha != args.checkpoint_sha256:
        raise ValueError("effective runtime checkpoint hash differs from the pinned artifact")
    # Follow-up paired preregistrations inherit the already frozen runtime
    # envelope without duplicating or silently changing it.
    frozen = prereg.get("frozen_runtime")
    if frozen is None:
        frozen = json.loads(args.prereg.with_name("prereg.json").read_text())["frozen_runtime"]
    iso_sha = digest(Path(args.iso))
    if iso_sha != frozen["iso"]["sha256"]:
        raise ValueError(f"ISO SHA-256 {iso_sha} differs from preregistration")
    code_paths = {
        "melee_llm/bots/__init__.py": ROOT / "melee_llm/bots/__init__.py",
        "melee_llm/bots/agent.py": ROOT / "melee_llm/bots/agent.py",
        "melee_llm/bots/bot_faynt.py": ROOT / "melee_llm/bots/bot_faynt.py",
        "melee_llm/bots/bot_meleebot.py": ROOT / "melee_llm/bots/bot_meleebot.py",
        "melee_llm/players.py": ROOT / "melee_llm/players.py",
        "melee_llm/runner.py": ROOT / "melee_llm/runner.py",
        "train/meleebot/features.py": ROOT / "train/meleebot/features.py",
        "train/meleebot/model.py": ROOT / "train/meleebot/model.py",
        "train/meleebot/play.py": ROOT / "train/meleebot/play.py",
        "bin/Slippi_Mainline_ExiAI.AppImage": ROOT / "bin/Slippi_Mainline_ExiAI.AppImage",
    }
    for name, path in code_paths.items():
        if digest(path) != frozen["sha256"][name]:
            raise ValueError(f"runtime component changed after preregistration: {name}")
    faynt_files = {
        "revision_file_sha256": VENDOR / "Faynt-Tournament/weights/Faynt-10M-Arena/.revision",
        "config_sha256": VENDOR / "Faynt-Tournament/weights/Faynt-10M-Arena/config.json",
        "controller_codec_sha256": VENDOR / "Faynt-Tournament/weights/Faynt-10M-Arena/controller_codec.py",
        "model_sha256": VENDOR / "Faynt-Tournament/weights/Faynt-10M-Arena/model.safetensors",
    }
    if cell["opponent"].startswith("faynt:"):
        for key, path in faynt_files.items():
            if digest(path) != frozen["faynt_10m_arena"][key]:
                raise ValueError(f"Faynt artifact changed after preregistration: {path.name}")
    args.out.mkdir(parents=True, exist_ok=False)

    own_arg = f"{args.run},delay=0,rank=UNKNOWN,win=None,temperature=1"
    candidate = MeleeBot(own_arg, device="cpu", threads=2, seed=cell["candidate_seed"])
    if not args.bot_python.exists():
        raise ValueError(f"bot Python is absent: {args.bot_python}")
    candidate.python = args.bot_python
    candidate.character = melee.Character.FOX
    if cell["opponent"] == "cpu:9":
        opponent_spec = "cpu:9"
    else:
        opponent_spec = (f"faynt:10M-Arena,device=cpu,threads=2,"
                         f"seed={cell['opponent_seed']}")
    opponent = make(opponent_spec, "FOX", log_dir=args.out / "opponent_logs")
    agents = {cell["candidate_port"]: candidate, 3 - cell["candidate_port"]: opponent}
    specs = {cell["candidate_port"]: f"meleebot:{own_arg}",
             3 - cell["candidate_port"]: opponent_spec}
    exit_on_term()
    results = play(
        agents, args.iso, melee.Stage[cell["stage"]], mode="fast", games=1,
        replay_dir=args.out / "replays", slippi_port=cell["slippi_port"],
        meta={"source": "own_fox_game", "label": cell["id"], "specs": specs,
              "candidate_port": cell["candidate_port"],
              "checkpoint_sha256": args.checkpoint_sha256},
    )
    if len(results) != 1:
        raise RuntimeError(f"expected one result, got {len(results)}")
    result = asdict(results[0])
    payload = {
        "schema": "own_fox_game_cell.v1",
        "cell": cell,
        "specs": specs,
        "checkpoint_sha256": args.checkpoint_sha256,
        "effective_checkpoint": {"path": str(effective_checkpoint),
                                 "resolved_path": str(effective_checkpoint.resolve()),
                                 "sha256": effective_sha,
                                 "samefile_as_argument": True},
        "bot_python": str(args.bot_python.resolve()),
        "iso_sha256": iso_sha,
        "runtime_sha256": frozen["sha256"],
        "faynt_artifacts": frozen["faynt_10m_arena"] if cell["opponent"].startswith("faynt:") else None,
        "result": result,
        "candidate_latency": candidate.latency(),
        "candidate_errors": candidate.errors,
    }
    (args.out / "result.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n")
    print(json.dumps(payload, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
