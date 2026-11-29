#!/usr/bin/env python3
"""Run one low-cost Dolphin game of exchange-counter v3 against Faynt Arena."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import melee
from melee_llm.agents.base import Agent
from melee_llm.players import make
from melee_llm.runner import play
from melee_llm.util import exit_on_term

from policy_v3_counter import ExchangeCounterPolicy


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CounterAgent(Agent):
    def __init__(self, metrics: Path):
        super().__init__(character=melee.Character.FOX)
        self.metrics = metrics

    @property
    def name(self):
        return "fox_contact:arena_exchange_counter_v3"

    def setup(self, controller, port, opponent_port):
        super().setup(controller, port, opponent_port)
        self.policy = ExchangeCounterPolicy(port, opponent_port)
        self.policy.setup(controller)

    def step(self, gs):
        self.policy.step(gs)

    def on_game_end(self, gs):
        self.metrics.write_text(json.dumps(self.policy.telemetry(), indent=2, sort_keys=True) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--iso", required=True)
    p.add_argument("--opponent", choices=("cpu9", "faynt_arena"), required=True)
    p.add_argument("--stage", choices=("BATTLEFIELD", "FINAL_DESTINATION"), default="BATTLEFIELD")
    p.add_argument("--candidate-port", type=int, choices=(1, 2), default=2)
    p.add_argument("--seed", type=int, default=3191)
    p.add_argument("--slippi-port", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    code = Path(__file__).with_name("policy_v3_counter.py")
    opponent_name = "cpu:9" if a.opponent == "cpu9" else "faynt:10M-Arena"
    freeze = {"schema": "arena_exchange_counter_v3_freeze.v1", "policy_sha256": sha(code),
              "opponent": opponent_name, "stage": a.stage,
              "candidate_port": a.candidate_port, "seed": a.seed, "slippi_port": a.slippi_port}
    (a.out / "freeze.json").write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n")
    opponent_port = 3 - a.candidate_port
    candidate = CounterAgent(a.out / "candidate_metrics.json")
    spec = ("cpu:9" if a.opponent == "cpu9" else
            f"faynt:10M-Arena,device=cpu,threads=2,seed={a.seed}")
    opponent = make(spec, "FOX", log_dir=a.out / "opponent_logs")
    exit_on_term()
    result = play({a.candidate_port: candidate, opponent_port: opponent}, a.iso,
                  melee.Stage[a.stage], mode="fast", games=1,
                  replay_dir=a.out / "replays", slippi_port=a.slippi_port,
                  meta={"source": "arena_exchange_counter_v3", **freeze})
    payload = {**freeze, "result": asdict(result[0])}
    (a.out / "result.json").write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n")
    print(json.dumps(payload, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
