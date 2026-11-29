"""Run an intentionally truncated 250-frame Dolphin transport/control smoke."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import melee

from melee_llm.bots import MeleeBot
from melee_llm.paths import DATA, VENDOR
from melee_llm.players import make
from melee_llm.runner import play


class SmokeComplete(RuntimeError):
    pass


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iso", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--checkpoint-sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=250)
    ap.add_argument("--slippi-port", type=int, default=52099)
    ap.add_argument("--bot-python", type=Path,
                    default=VENDOR / "Faynt-Tournament/.venv/bin/python")
    args = ap.parse_args()
    if digest(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("checkpoint changed after preflight")
    effective_checkpoint = DATA / "train" / "runs" / args.run / "last.pt"
    if not effective_checkpoint.exists() or not effective_checkpoint.samefile(args.checkpoint):
        raise ValueError("the named run does not resolve to the pinned checkpoint")
    if digest(effective_checkpoint) != args.checkpoint_sha256:
        raise ValueError("effective runtime checkpoint hash differs from the pinned artifact")
    args.out.mkdir(parents=True, exist_ok=False)

    arg = f"{args.run},delay=0,rank=UNKNOWN,win=None,temperature=1"
    candidate = MeleeBot(arg, device="cpu", threads=2, seed=2026112999)
    if not args.bot_python.exists():
        raise ValueError(f"bot Python is absent: {args.bot_python}")
    candidate.python = args.bot_python
    candidate.character = melee.Character.FOX
    agents = {1: candidate, 2: make("cpu:1", "FOX")}
    seen = 0

    def observer(event, info):
        nonlocal seen
        if event == "frame":
            seen += 1
            if seen >= args.frames:
                raise SmokeComplete("intentional smoke boundary")

    intentional_stop = False
    try:
        play(agents, args.iso, melee.Stage.BATTLEFIELD, mode="fast", games=1,
             replay_dir=args.out / "replays", slippi_port=args.slippi_port,
             observer=observer,
             meta={"source": "own_fox_transport_smoke", "label": "250_frames",
                   "checkpoint_sha256": args.checkpoint_sha256})
    except SmokeComplete:
        intentional_stop = True

    replays = list((args.out / "replays").rglob("*.slp"))
    payload = {
        "schema": "own_fox_transport_smoke.v1",
        "intentional_stop": intentional_stop,
        "requested_frames": args.frames,
        "observed_frames": seen,
        "checkpoint_sha256": args.checkpoint_sha256,
        "effective_checkpoint": {"path": str(effective_checkpoint),
                                 "resolved_path": str(effective_checkpoint.resolve()),
                                 "samefile_as_argument": True},
        "bot_python": str(args.bot_python.resolve()),
        "candidate_errors": candidate.errors,
        "candidate_latency": candidate.latency(),
        "replays": [{"path": str(p), "bytes": p.stat().st_size, "sha256": digest(p)}
                    for p in replays],
    }
    payload["passed"] = bool(intentional_stop and seen == args.frames and
                             candidate.model_ms and candidate.errors == 0 and
                             len(replays) == 1 and replays[0].stat().st_size > 0)
    (args.out / "smoke.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))
    if not payload["passed"]:
        raise SystemExit("transport smoke failed")


if __name__ == "__main__":
    main()
