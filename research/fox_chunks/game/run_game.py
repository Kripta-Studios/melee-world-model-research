"""Run one frozen causal-chunk A/B Dolphin cell."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys

import melee

from melee_llm.agents.base import Agent
from melee_llm.bots.agent import apply_controller
from melee_llm.players import make
from melee_llm.runner import play
from melee_llm.util import exit_on_term


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ChunkAgent(Agent):
    def __init__(self, checkpoint: Path, arm: str, port: int, opponent_port: int,
                 metrics: Path):
        super().__init__(character=melee.Character.FOX)
        adapter_dir = Path(__file__).resolve().parents[1] / "adapter"
        if str(adapter_dir) not in sys.path:
            sys.path.insert(0, str(adapter_dir))
        from dolphin_adapter import DolphinPolicyAdapter
        self.policy = DolphinPolicyAdapter(checkpoint, arm, port, opponent_port,
                                           device="cpu", threads=1)
        self.arm, self.checkpoint, self.metrics = arm, checkpoint, metrics
        self.frames = self.none_frames = 0
        self.nonfinite = self.out_of_range = 0

    @property
    def name(self) -> str:
        return f"fox_chunks:{self.arm}"

    def step(self, gs) -> None:
        ctrl = self.policy.act(gs)
        if ctrl is None:
            self.none_frames += 1
            return
        self.frames += 1
        values = (*ctrl["main"], *ctrl["c"], ctrl["l"], ctrl["r"])
        self.nonfinite += sum(not math.isfinite(float(value)) for value in values)
        self.out_of_range += sum(not 0.0 <= float(value) <= 1.0 for value in values)
        apply_controller(self.controller, ctrl)

    def on_game_end(self, gs) -> None:
        state = self.policy.controller
        payload = {
            "schema": "fox_chunks_dolphin_telemetry.v1",
            "arm": self.arm,
            "checkpoint_sha256": sha(self.checkpoint),
            "checkpoint_metadata_arm": self.policy.metadata["arm"],
            "controller_frames": self.frames,
            "none_frames": self.none_frames,
            "nonfinite_values": self.nonfinite,
            "out_of_range_values": self.out_of_range,
            "replans": state.replans,
            "interruptions": state.interruptions,
            "completed_lengths": state.completed_lengths,
            "event_counts": dict(sorted(state.event_counts.items())),
        }
        self.metrics.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def opponent_spec(opponent: str, seed: int) -> str:
    if opponent == "cpu9":
        return "cpu:9"
    if opponent == "faynt_base":
        return f"faynt:10M-Base,device=cpu,threads=1,seed={seed}"
    if opponent == "faynt_arena":
        return f"faynt:10M-Arena,device=cpu,threads=1,seed={seed}"
    raise ValueError(opponent)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iso", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--arm", choices=("next_control", "chunk_4_8"), required=True)
    parser.add_argument("--opponent", choices=("cpu9", "faynt_base", "faynt_arena"), required=True)
    parser.add_argument("--phase", choices=("smoke", "main", "replica"), required=True)
    parser.add_argument("--stage", choices=("BATTLEFIELD", "FINAL_DESTINATION"), required=True)
    parser.add_argument("--candidate-port", type=int, choices=(1, 2), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--slippi-port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=False)
    metrics = args.out / "candidate_metrics.json"
    candidate = ChunkAgent(args.checkpoint.resolve(), args.arm, args.candidate_port,
                           3 - args.candidate_port, metrics)
    opponent = make(opponent_spec(args.opponent, args.seed), "FOX",
                    log_dir=args.out / f"p{3 - args.candidate_port}_logs")
    agents = {args.candidate_port: candidate, 3 - args.candidate_port: opponent}
    specs = {args.candidate_port: candidate.name,
             3 - args.candidate_port: opponent_spec(args.opponent, args.seed)}
    exit_on_term()
    results = play(
        agents, args.iso, melee.Stage[args.stage], mode="fast", games=1,
        replay_dir=args.out / "replays", slippi_port=args.slippi_port,
        meta={"source": "fox_chunks_dolphin_ab", "phase": args.phase,
              "arm": args.arm, "opponent": args.opponent, "specs": specs,
              "policy_seed": args.seed, "candidate_port": args.candidate_port,
              "checkpoint_sha256": sha(args.checkpoint)},
    )
    if len(results) != 1:
        raise RuntimeError(f"expected one result, got {len(results)}")
    payload = {
        "schema": "fox_chunks_dolphin_game.v1", "phase": args.phase,
        "arm": args.arm, "opponent": args.opponent, "stage": args.stage,
        "candidate_port": args.candidate_port, "policy_seed": args.seed,
        "slippi_port": args.slippi_port,
        "checkpoint_sha256": sha(args.checkpoint), "specs": specs,
        "result": asdict(results[0]),
    }
    (args.out / "result.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n")
    print(json.dumps(payload, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
