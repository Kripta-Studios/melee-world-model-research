"""Run one standard-board neutral2 vs Phillip GM validation game."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import melee

from melee_llm.players import make
from melee_llm.runner import play
from melee_llm.util import exit_on_term


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iso", required=True)
    parser.add_argument("--stage", choices=("BATTLEFIELD", "FINAL_DESTINATION"), required=True)
    parser.add_argument("--candidate-port", type=int, choices=(1, 2), required=True)
    parser.add_argument("--slippi-port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=False)
    metrics = args.out / "candidate_metrics.json"
    candidate = (
        "faynt:10M-Arena,neutral2=1,device=cpu,threads=1,"
        f"metrics={metrics},selector={args.selector}"
    )
    opponent = "phillip:gm"
    specs = {args.candidate_port: candidate, 3 - args.candidate_port: opponent}
    agents = {port: make(spec, "FOX", log_dir=args.out / f"p{port}_logs")
              for port, spec in specs.items()}
    # Performance-only upstream knob: it changes ORT scheduling, not weights,
    # seed, inputs, delay or policy outputs.
    agents[3 - args.candidate_port].config["threads"] = 1
    exit_on_term()
    [result] = play(
        agents, args.iso, melee.Stage[args.stage], mode="fast", games=1,
        replay_dir=args.out / "replays", slippi_port=args.slippi_port,
        meta={"source": "fox_neutral2_official_probe", "label": args.out.name,
              "specs": specs, "candidate_port": args.candidate_port,
              "board_track": "realtime", "game_track": "shared"},
    )
    bot_stats = {
        str(port): {
            "name": agent.name,
            "latency": agent.latency(),
            "errors": agent.errors,
            "info": agent.info,
        }
        for port, agent in agents.items() if hasattr(agent, "latency")
    }
    payload = {
        "schema": "fox_neutral2_official_phillip_gm_game.v1",
        "stage": args.stage,
        "candidate_port": args.candidate_port,
        "slippi_port": args.slippi_port,
        "specs": specs,
        "policy_seed_faynt": 0,
        "mode": "fast",
        "board_track": "realtime",
        "game_track": "shared",
        "deadline": "none: both entrants act every frame; fast mode waits for each decision",
        "process_wall_timeout_seconds": 1500,
        "runtime_performance_config": {"phillip_onnx_threads": 1},
        "result": asdict(result),
        "bot_stats": bot_stats,
    }
    (args.out / "result.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n")
    print(json.dumps(payload, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
