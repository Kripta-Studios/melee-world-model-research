"""Real-weight parity probe for the installed Dolphin ``neutral2`` wrapper.

This does not launch Dolphin.  It imports the real upstream and adapted
``bot_faynt.py`` modules, loads the same Arena checkpoint twice on Mac CPU,
feeds identical ineligible parsed states, and compares every controller API
call plus the final temperature-1 generator state.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace


BUTTONS = ("A", "B", "X", "Y", "Z", "L", "R", "D_UP")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_exact_parity(state_name: str, upstream, adapted) -> None:
    if len(upstream) != len(adapted):
        raise AssertionError(
            f"{state_name}: event count differs: {len(upstream)} != {len(adapted)}")
    for index, (left, right) in enumerate(zip(upstream, adapted)):
        if left != right:
            raise AssertionError(f"{state_name}: event {index} differs: {left!r} != {right!r}")


def assert_positive_application(reason, sampled, applied, farm_selected) -> None:
    """Require an actual intervention equal to the independently loaded selector."""
    import numpy as np

    if reason != "greedy_low_confidence":
        raise AssertionError(f"positive path has unexpected reason: {reason}")
    if np.array_equal(sampled, applied):
        raise AssertionError("positive path did not change the sampled controller")
    if not np.array_equal(applied, farm_selected):
        raise AssertionError("adapter output differs from farm selector output")


def _controller_state():
    stick = lambda x=0.5, y=0.5: SimpleNamespace(x=x, y=y)
    return SimpleNamespace(
        main_stick=stick(), c_stick=stick(), shoulder=0.0,
        buttons=SimpleNamespace(**{name: False for name in BUTTONS}),
    )


def _nana():
    return SimpleNamespace(
        exists=False, percent=0, facing=True, x=0.0, y=0.0, action=14,
        invulnerable=False, character=2, jumps_left=0,
        shield_strength=0.0, on_ground=False,
    )


def _player(*, x=0.0, y=0.0, percent=30, on_ground=True):
    return SimpleNamespace(
        percent=percent, facing=True, x=x, y=y, action=14,
        invulnerable=False, character=2, jumps_left=2,
        shield_strength=60.0, on_ground=on_ground,
        controller=_controller_state(), nana=_nana(),
    )


def game(*, x=0.0, y=0.0, percent=30, on_ground=True, rival_y=0.0):
    empty_item = lambda: SimpleNamespace(exists=False, type=0, state=0, x=0.0, y=0.0)
    return SimpleNamespace(
        p0=_player(x=x, y=y, percent=percent, on_ground=on_ground),
        p1=_player(x=10.0, y=rival_y), stage=24,
        randall=SimpleNamespace(x=0.0, y=0.0),
        fod_platforms=SimpleNamespace(left=0.0, right=0.0),
        items=SimpleNamespace(**{f"item_{i}": empty_item() for i in range(15)}),
    )


class FixedParser:
    def __init__(self, current):
        self.current = current

    def get_game(self, _gs):
        return self.current


class RecordingController:
    def __init__(self):
        self.events = []

    @staticmethod
    def _button_name(button):
        return getattr(button, "name", str(button))

    def tilt_analog(self, button, x, y):
        self.events.append(("tilt", self._button_name(button), float(x), float(y)))

    def press_shoulder(self, button, value):
        self.events.append(("shoulder", self._button_name(button), float(value)))

    def press_button(self, button):
        self.events.append(("press", self._button_name(button)))

    def release_button(self, button):
        self.events.append(("release", self._button_name(button)))


def events_for_packed(packed):
    """Apply a packed controller through the same public calls as Bot.act."""
    import melee

    controller = RecordingController()
    button = melee.enums.Button
    controller.tilt_analog(button.BUTTON_MAIN, packed[0], packed[1])
    controller.tilt_analog(button.BUTTON_C, packed[2], packed[3])
    controller.press_shoulder(button.BUTTON_L, packed[4])
    for name, value in zip(BUTTONS, packed[5:]):
        (controller.press_button if value > 0.5 else controller.release_button)(
            button[f"BUTTON_{name}"])
    return controller.events


def _bot(module, weights: Path, *, neutral2: bool, selector: Path, seed: int, threads: int):
    module.WEIGHTS = weights.parent
    config = {"model": weights.name.removeprefix("Faynt-"), "device": "cpu",
              "threads": threads, "seed": seed}
    if neutral2:
        config.update({"neutral2": "1", "selector": str(selector)})
    bot = module.Bot({"config": config, "port": 1, "opponent_port": 2})
    bot.cache = bot.model.init_cache(1, device=bot.device)
    return bot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-bot", type=Path, required=True)
    parser.add_argument("--adapted-bot", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--positive-seeds", type=int, default=256)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    import torch

    upstream_module = load_module("faynt_upstream_bot_probe", args.upstream_bot)
    adapted_module = load_module("faynt_adapted_bot_probe", args.adapted_bot)
    farm_selector = load_module("faynt_farm_selector_probe", args.selector)
    upstream = _bot(upstream_module, args.weights, neutral2=False,
                    selector=args.selector, seed=args.seed, threads=args.threads)
    adapted = _bot(adapted_module, args.weights, neutral2=True,
                   selector=args.selector, seed=args.seed, threads=args.threads)

    states = [
        ("airborne", game(on_ground=False)),
        ("outside_center", game(x=50.0)),
        ("high_percent", game(percent=100)),
        ("self_below_floor", game(y=-6.0)),
        ("rival_below_floor", game(rival_y=-6.0)),
    ]
    frame = SimpleNamespace(frame=0)
    records = []
    for index, (name, state) in enumerate(states):
        upstream.parser, adapted.parser = FixedParser(state), FixedParser(state)
        frame.frame = index
        upstream_controller, adapted_controller = RecordingController(), RecordingController()
        upstream.act(frame, upstream_controller, False)
        adapted.act(frame, adapted_controller, False)
        assert_exact_parity(name, upstream_controller.events, adapted_controller.events)
        records.append({"state": name, "events": adapted_controller.events})

    if not torch.equal(upstream.generator.get_state(), adapted.generator.get_state()):
        raise AssertionError("temperature-1 generator states differ after parity sequence")
    abstention_summary = adapted.neutral2_metrics.summary()
    if (abstention_summary["frames"] != len(states)
            or abstention_summary["reasons"] != {"ineligible_context": len(states)}):
        raise AssertionError(f"unexpected selector accounting: {abstention_summary}")

    eligible = game(x=0.0, y=0.0, percent=30, on_ground=True, rival_y=0.0)
    capture = {}
    adapter_selector = adapted.neutral2_select

    def recording_selector(current_game, sampled, greedy, sampled_logp, greedy_logp):
        selected, reason = adapter_selector(
            current_game, sampled, greedy, sampled_logp, greedy_logp)
        capture.update({
            "game": current_game,
            "sampled": sampled.copy(),
            "greedy": greedy.copy(),
            "sampled_logp": float(sampled_logp),
            "greedy_logp": float(greedy_logp),
            "selected": selected.copy(),
            "reason": reason,
        })
        return selected, reason

    adapted.neutral2_select = recording_selector
    positive = None
    for positive_seed in range(args.positive_seeds):
        capture.clear()
        adapted.cache = adapted.model.init_cache(1, device=adapted.device)
        adapted.generator.manual_seed(positive_seed)
        adapted.parser = FixedParser(eligible)
        adapted.last = None
        frame.frame = 1000 + positive_seed
        applied_controller = RecordingController()
        adapted.act(frame, applied_controller, False)
        if capture["reason"] != "greedy_low_confidence":
            continue

        farm_selected, farm_reason = farm_selector.select_neutral2(
            capture["game"], capture["sampled"], capture["greedy"],
            capture["sampled_logp"], capture["greedy_logp"])
        assert_positive_application(
            capture["reason"], capture["sampled"], capture["selected"], farm_selected)
        if farm_reason != capture["reason"]:
            raise AssertionError(
                f"farm selector reason differs: {farm_reason} != {capture['reason']}")
        expected_controller = adapted_module.controller_of(farm_selected)
        if adapted.last != expected_controller:
            raise AssertionError("adapter last controller differs from selected farm controller")
        expected_events = events_for_packed(farm_selected)
        assert_exact_parity("eligible_positive", expected_events, applied_controller.events)
        positive = {
            "seed": positive_seed,
            "attempts": positive_seed + 1,
            "reason": capture["reason"],
            "sampled_logp": capture["sampled_logp"],
            "greedy_logp": capture["greedy_logp"],
            "logp_advantage": capture["greedy_logp"] - capture["sampled_logp"],
            "sampled_packed": capture["sampled"].tolist(),
            "greedy_packed": capture["greedy"].tolist(),
            "applied_packed": capture["selected"].tolist(),
            "applied_events": applied_controller.events,
            "exact_farm_selector_output": True,
            "exact_selected_controller_application": True,
            "changed_from_temperature_1_sample": True,
        }
        break
    if positive is None:
        raise AssertionError(
            f"no positive neutral2 intervention found in {args.positive_seeds} controlled seeds")

    event_bytes = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    payload = {
        "schema": "faynt_dolphin_neutral2_real_weight_parity.v2",
        "device": "cpu",
        "temperature": 1.0,
        "seed": args.seed,
        "states": [name for name, _ in states],
        "frames": len(states),
        "events_per_frame": [len(record["events"]) for record in records],
        "applied_events_sha256": hashlib.sha256(event_bytes).hexdigest(),
        "exact_applied_input_parity": True,
        "exact_generator_state_parity": True,
        "abstention_selector_summary": abstention_summary,
        "positive_intervention": positive,
        "sha256": {
            "upstream_bot_faynt.py": sha256(args.upstream_bot),
            "adapted_bot_faynt.py": sha256(args.adapted_bot),
            "selector": sha256(args.selector),
            "model.safetensors": sha256(args.weights / "model.safetensors"),
            "config.json": sha256(args.weights / "config.json"),
        },
        "torch": torch.__version__,
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
