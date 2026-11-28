"""Run one preregistered neutral2-vs-Faynt Dolphin game."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path


def policy_specs(candidate_port: int, metrics: Path, selector: Path):
    """Return frozen specs; omitting seed intentionally selects Faynt default 0."""
    candidate = (
        f"faynt:10M-Arena,neutral2=1,device=cpu,threads=1,"
        f"metrics={metrics},selector={selector}"
    )
    baseline = "faynt:10M-Arena,device=cpu,threads=1"
    return {candidate_port: candidate, 3 - candidate_port: baseline}


def main() -> None:
    import melee
    from melee_llm.players import make
    from melee_llm.runner import play
    from melee_llm.util import exit_on_term

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iso", required=True)
    parser.add_argument("--stage", choices=("BATTLEFIELD", "FINAL_DESTINATION"), required=True)
    parser.add_argument("--candidate-port", type=int, choices=(1, 2), required=True)
    parser.add_argument("--slippi-port", type=int, required=True)
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--repetition", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=False)
    replay_dir = args.out / "replays"
    metrics = args.out / "candidate_metrics.json"
    specs = policy_specs(args.candidate_port, metrics.resolve(), args.selector.resolve())
    agents = {port: make(spec, "FOX", log_dir=args.out / f"p{port}_logs")
              for port, spec in specs.items()}
    exit_on_term()
    results = play(
        agents, args.iso, melee.Stage[args.stage], mode="fast", games=1,
        replay_dir=replay_dir, slippi_port=args.slippi_port,
        meta={"source": "fox_neutral2_faynt32_dolphin", "game_id": args.game_id,
              "repetition": args.repetition, "specs": specs,
              "policy_seed": 0, "policy_seed_source": "Faynt default",
              "candidate_port": args.candidate_port},
    )
    if len(results) != 1:
        raise RuntimeError(f"expected one result, got {len(results)}")
    payload = {
        "schema": "fox_neutral2_faynt32_game.v1",
        "game_id": args.game_id,
        "repetition": args.repetition,
        "stage": args.stage,
        "candidate_port": args.candidate_port,
        "policy_seed": 0,
        "policy_seed_source": "implicit Faynt default; seed option omitted",
        "slippi_port": args.slippi_port,
        "specs": specs,
        "result": asdict(results[0]),
    }
    (args.out / "result.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n")
    print(json.dumps(payload, sort_keys=True, default=float))


if __name__ == "__main__":
    main()

