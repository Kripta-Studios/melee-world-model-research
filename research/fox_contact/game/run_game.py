"""Run one Fox-contact candidate/control game in the shared Dolphin harness."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from research.fox_contact.game.tactical_policy import TacticalPolicy
from research.fox_contact.student.dolphin_adapter import StudentDolphinPolicy
from research.fox_contact.student.winner_adapter import WinnerStudentPolicy
from research.fox_contact.predicate_student.policy import PredicateStudentPolicy
from research.fox_contact.duelist.policy_v4 import ContactDuelistPolicy


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_freeze(path: Path | None) -> tuple[str | None, dict | None]:
    if path is None:
        return None, None
    payload = json.loads(path.read_text())
    if payload.get("schema") != "fox_contact_freeze.v1":
        raise ValueError("unexpected freeze manifest schema")
    for item in payload.get("artifacts", []):
        target = Path(item["path"])
        if not target.is_absolute():
            target = ROOT / target
        if not target.is_file() or sha256(target) != item["sha256"]:
            raise ValueError(f"freeze artifact drift: {target}")
    return sha256(path), payload


def _load_selector(path: Path, port: int, opponent_port: int, variant: str = "selector"):
    """Load contact's agreed adapter while tolerating its factory spelling."""
    module_name = {
        "selector": "research.fox_contact.selector.dolphin_adapter",
        "selector_v4": "research.fox_contact.selector.dolphin_adapter_v4",
        "selector_v4_prior": "research.fox_contact.selector.dolphin_adapter_v4_prior",
        "selector_v5": "research.fox_contact.selector.dolphin_adapter_v5",
        "selector_v5_prior": "research.fox_contact.selector.dolphin_adapter_v5_prior",
    }[variant]
    module = importlib.import_module(module_name)
    kwargs = {"selector": path, "port": port, "opponent_port": opponent_port,
              "device": "cpu", "threads": 1}
    if hasattr(module, "ContactDolphinPolicy"):
        return module.ContactDolphinPolicy(**kwargs)
    if hasattr(module, "make_policy"):
        return module.make_policy(**kwargs)
    raise RuntimeError("selector adapter exposes neither ContactDolphinPolicy nor make_policy")


class ContactAgent(Agent):
    def __init__(self, policy: str, port: int, opponent_port: int,
                 selector: Path | None, metrics: Path):
        super().__init__(character=melee.Character.FOX)
        if policy == "tactical":
            self.policy = TacticalPolicy(port, opponent_port)
        elif policy in ("selector", "selector_v4", "selector_v4_prior", "selector_v5", "selector_v5_prior"):
            if selector is None:
                raise ValueError("selector policy requires --selector")
            self.policy = _load_selector(selector, port, opponent_port, policy)
        elif policy == "student":
            if selector is None:
                raise ValueError("student policy requires --selector pointing to student_policy.ts")
            self.policy = StudentDolphinPolicy(selector, port, opponent_port,
                                               device="cpu", threads=1)
        elif policy == "winner_student":
            if selector is None:
                raise ValueError("winner_student requires --selector pointing to winner_policy.npz")
            self.policy = WinnerStudentPolicy(selector, port, opponent_port)
        elif policy == "predicate_student":
            if selector is None:
                raise ValueError("predicate_student requires --selector pointing to predicate_student.npz")
            self.policy = PredicateStudentPolicy(selector, port, opponent_port)
        elif policy == "duelist_v4":
            self.policy = ContactDuelistPolicy(port, opponent_port)
        elif policy == "human":
            if selector is None:
                raise ValueError("human policy requires --selector pointing to contact_policy.ts")
            from research.fox_contact.human.dolphin_adapter import HumanDolphinPolicy
            self.policy = HumanDolphinPolicy(selector, port, opponent_port,
                                             device="cpu", threads=1)
        else:
            raise ValueError(policy)
        self.policy_name, self.metrics = policy, metrics
        self.frames = self.none_frames = self.nonfinite = self.out_of_range = 0

    @property
    def name(self) -> str:
        return f"fox_contact:{self.policy_name}"

    def setup(self, controller, port: int, opponent_port: int) -> None:
        super().setup(controller, port, opponent_port)
        if self.policy_name in ("winner_student", "predicate_student", "duelist_v4"):
            self.policy.setup(controller)

    def step(self, gs) -> None:
        if self.policy_name in ("winner_student", "predicate_student", "duelist_v4"):
            self.frames += 1
            self.policy.step(gs)
            return
        ctrl = self.policy.act(gs)
        if ctrl is None:
            self.none_frames += 1
            return
        self.frames += 1
        values = (*ctrl["main"], *ctrl["c"], ctrl["l"], ctrl["r"])
        self.nonfinite += sum(not math.isfinite(float(v)) for v in values)
        self.out_of_range += sum(not 0 <= float(v) <= 1 for v in values)
        apply_controller(self.controller, ctrl)

    def on_game_end(self, gs) -> None:
        extra = self.policy.telemetry() if hasattr(self.policy, "telemetry") else {}
        if hasattr(self.policy, "counters"):
            extra = {**extra, "adapter_counters": dict(self.policy.counters)}
        payload = {"schema": "fox_contact_controller_metrics.v1",
                   "policy": self.policy_name, "controller_frames": self.frames,
                   "none_frames": self.none_frames, "nonfinite_values": self.nonfinite,
                   "out_of_range_values": self.out_of_range, "policy_metrics": extra}
        self.metrics.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def opponent_spec(opponent: str, seed: int) -> str:
    return {"cpu9": "cpu:9", "faynt_base": f"faynt:10M-Base,device=cpu,threads=1,seed={seed}",
            "faynt_arena": f"faynt:10M-Arena,device=cpu,threads=1,seed={seed}"}[opponent]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iso", required=True)
    ap.add_argument("--policy", choices=("tactical", "selector", "selector_v4", "selector_v4_prior", "selector_v5", "selector_v5_prior", "student", "winner_student", "predicate_student", "duelist_v4", "human", "neutral2"), required=True)
    ap.add_argument("--selector", type=Path)
    ap.add_argument("--opponent", choices=("cpu9", "faynt_base", "faynt_arena"), default="cpu9")
    ap.add_argument("--stage", choices=("BATTLEFIELD", "FINAL_DESTINATION"), required=True)
    ap.add_argument("--candidate-port", type=int, choices=(1, 2), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--slippi-port", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--freeze-manifest", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    freeze_hash, freeze = verify_freeze(args.freeze_manifest)
    opponent_port = 3 - args.candidate_port
    if args.policy == "neutral2":
        if args.selector is None:
            raise ValueError("neutral2 requires --selector override path")
        candidate_spec = (f"faynt:10M-Arena,neutral2=1,device=cpu,threads=1,seed={args.seed},"
                          f"metrics={(args.out / 'candidate_metrics.json').resolve()},"
                          f"selector={args.selector.resolve()}")
        candidate = make(candidate_spec, "FOX", log_dir=args.out / f"p{args.candidate_port}_logs")
    else:
        candidate = ContactAgent(args.policy, args.candidate_port, opponent_port,
                                 args.selector, args.out / "candidate_metrics.json")
        candidate_spec = candidate.name
    opp_spec = opponent_spec(args.opponent, args.seed)
    opponent = make(opp_spec, "FOX", log_dir=args.out / f"p{opponent_port}_logs")
    specs = {args.candidate_port: candidate_spec, opponent_port: opp_spec}
    selector_hash = sha256(args.selector) if args.selector and args.selector.is_file() else None
    exit_on_term()
    results = play({args.candidate_port: candidate, opponent_port: opponent}, args.iso,
                   melee.Stage[args.stage], mode="fast", games=1,
                   replay_dir=args.out / "replays", slippi_port=args.slippi_port,
                   meta={"source": "fox_contact_game", "policy": args.policy,
                         "opponent": args.opponent, "stage": args.stage,
                         "policy_seed": args.seed, "candidate_port": args.candidate_port,
                         "selector_sha256": selector_hash,
                         "freeze_manifest_sha256": freeze_hash, "specs": specs})
    if len(results) != 1:
        raise RuntimeError(f"expected one result, got {len(results)}")
    payload = {"schema": "fox_contact_game.v1", "policy": args.policy,
               "opponent": args.opponent, "stage": args.stage,
               "candidate_port": args.candidate_port, "policy_seed": args.seed,
               "slippi_port": args.slippi_port, "selector_sha256": selector_hash,
               "freeze_manifest_sha256": freeze_hash,
               "freeze_label": None if freeze is None else freeze.get("label"),
               "specs": specs, "result": asdict(results[0])}
    (args.out / "result.json").write_text(json.dumps(payload, indent=2, sort_keys=True,
                                                      default=float) + "\n")
    print(json.dumps(payload, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
