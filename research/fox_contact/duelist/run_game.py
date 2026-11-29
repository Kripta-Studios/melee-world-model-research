"""Run the independent Duelist policy against CPU9 or Faynt in Dolphin."""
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

from research.fox_contact.duelist.policy import DuelistPolicy


HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DuelistAgent(Agent):
    def __init__(self, metrics: Path, variant: str = "v1"):
        super().__init__(character=melee.Character.FOX)
        self.metrics = metrics
        self.variant = variant

    @property
    def name(self) -> str:
        return f"fox_contact:duelist_{self.variant}"

    def setup(self, controller, port: int, opponent_port: int) -> None:
        super().setup(controller, port, opponent_port)
        if self.variant == "v6":
            from research.fox_contact.duelist.policy_v6 import ReservedRecoveryDuelistPolicy
            self.policy = ReservedRecoveryDuelistPolicy(port, opponent_port, style="reserved_recovery")
        elif self.variant == "v5":
            from research.fox_contact.duelist.policy_v5 import GuardedContactDuelistPolicy
            self.policy = GuardedContactDuelistPolicy(port, opponent_port, style="guarded_contact")
        elif self.variant == "v4_off":
            from research.fox_contact.duelist.policy_v4_ab import ContactDuelistNoLedgeGuard
            self.policy = ContactDuelistNoLedgeGuard(port, opponent_port, style="contact_first_guard_off")
        elif self.variant == "v4":
            from research.fox_contact.duelist.policy_v4 import ContactDuelistPolicy
            self.policy = ContactDuelistPolicy(port, opponent_port, style="contact_first")
        elif self.variant == "v2":
            from research.fox_contact.duelist.policy_v2 import AntiEntryDuelistPolicy
            self.policy = AntiEntryDuelistPolicy(port, opponent_port, style="anti_entry")
        else:
            self.policy = DuelistPolicy(port, opponent_port)
        self.policy.setup(controller)

    def step(self, gs) -> None:
        self.policy.step(gs)

    def on_game_end(self, gs) -> None:
        self.metrics.write_text(json.dumps(self.policy.telemetry(), indent=2, sort_keys=True) + "\n")


def opponent_spec(name: str, seed: int) -> str:
    return {"cpu9": "cpu:9",
            "faynt_base": f"faynt:10M-Base,device=cpu,threads=1,seed={seed}",
            "faynt_arena": f"faynt:10M-Arena,device=cpu,threads=1,seed={seed}"}[name]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iso", required=True)
    ap.add_argument("--opponent", choices=("cpu9", "faynt_base", "faynt_arena"), required=True)
    ap.add_argument("--variant", choices=("v1", "v2", "v4", "v4_off", "v5", "v6"), default="v1")
    ap.add_argument("--stage", choices=("BATTLEFIELD", "FINAL_DESTINATION"), required=True)
    ap.add_argument("--candidate-port", type=int, choices=(1, 2), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--slippi-port", type=int, required=True)
    ap.add_argument("--amendment", default="")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    opp_port = 3 - args.candidate_port
    candidate = DuelistAgent(args.out / "candidate_metrics.json", args.variant)
    spec = opponent_spec(args.opponent, args.seed)
    opponent = make(spec, "FOX", log_dir=args.out / f"p{opp_port}_logs")
    code_paths = [HERE / "policy.py", HERE / "run_game.py"]
    if args.variant == "v2":
        code_paths.append(HERE / "policy_v2.py")
    elif args.variant == "v4":
        code_paths.append(HERE / "policy_v4.py")
    elif args.variant == "v4_off":
        code_paths.extend((HERE / "policy_v4.py", HERE / "policy_v4_ab.py"))
    elif args.variant == "v5":
        code_paths.extend((HERE / "policy_v4.py", HERE / "policy_v5.py"))
    elif args.variant == "v6":
        code_paths.extend((HERE / "policy_v4.py", HERE / "policy_v6.py"))
    code_hashes = {p.name: sha256(p) for p in code_paths}
    frozen = {"schema": "fox_contact_duelist_freeze.v1", "code_sha256": code_hashes,
              "opponent": args.opponent, "stage": args.stage, "seed": args.seed,
              "variant": args.variant, "candidate_port": args.candidate_port,
              "slippi_port": args.slippi_port, "amendment": args.amendment or None}
    (args.out / "freeze.json").write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n")

    exit_on_term()
    results = play({args.candidate_port: candidate, opp_port: opponent}, args.iso,
                   melee.Stage[args.stage], mode="fast", games=1,
                   replay_dir=args.out / "replays", slippi_port=args.slippi_port,
                   meta={"source": "fox_contact_duelist", "opponent": args.opponent,
                         "stage": args.stage, "policy_seed": args.seed,
                         "candidate_port": args.candidate_port,
                         "specs": {args.candidate_port: candidate.name, opp_port: spec},
                         "code_sha256": code_hashes})
    payload = {**frozen, "result": asdict(results[0])}
    (args.out / "result.json").write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n")
    print(json.dumps(payload, sort_keys=True, default=float))


if __name__ == "__main__":
    main()

