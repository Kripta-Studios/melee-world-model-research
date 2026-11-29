"""Compare the two frozen selectors on every observation in one Slippi replay."""

import argparse
import hashlib
import json
from pathlib import Path

from melee_llm.runner import replay_states
from melee_llm.state import LEDGE
from research.fox_contact.macro_curriculum.ledge_policy import LedgeContextPolicy
from research.fox_contact.macro_curriculum.policy import ContextMacroPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--port", required=True, type=int, choices=(1, 2))
    args = parser.parse_args()
    weights = json.loads(Path(__file__).with_name("result.json").read_bytes())["incumbent_weights"]
    baseline = ContextMacroPolicy(args.port, 3 - args.port, weights)
    candidate = LedgeContextPolicy(args.port, 3 - args.port, weights)
    frames = ledge = changed_ledge = changed_elsewhere = 0
    for observation in replay_states(args.replay):
        old, new = baseline.decide(observation), candidate.decide(observation)
        frames += 1
        if observation.players[args.port].action in LEDGE:
            ledge += 1
            changed_ledge += old != new
            if new != {"action": "ledge", "ledge": "getup"}:
                raise ValueError(f"Missing get-up at frame {observation.frame}")
        else:
            changed_elsewhere += old != new
    print(json.dumps({"replay_sha256": hashlib.sha256(args.replay.read_bytes()).hexdigest(),
                      "frames": frames, "ledge": ledge, "changed_ledge": changed_ledge,
                      "changed_elsewhere": changed_elsewhere}))
    if not changed_ledge or changed_elsewhere:
        raise ValueError("Replay does not demonstrate a ledge-only intervention")


if __name__ == "__main__":
    main()
