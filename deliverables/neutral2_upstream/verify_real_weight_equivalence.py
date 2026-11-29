"""Compare the delivered neutral2 bot with the frozen evaluated adapter.

This is a no-Dolphin, real-weight probe. It reconstructs the legacy adapter
from the pinned upstream source plus the frozen installer/selector, imports the
public bot from a checkout where the delivery patch is applied, and feeds both
identical parsed states with identical CPU RNG/cache initialization.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile


PUBLIC_BASE = "b905644c2770c343d8b46801e06836c497eca3cd"
LEGACY_BASE = "4e71803d504143a958bedc922755379f6b6986dc"
BUTTONS = ("A", "B", "X", "Y", "Z", "L", "R", "D_UP")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git_blob(checkout: Path, revision: str, path: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(checkout), "show", f"{revision}:{path}"],
        check=True, capture_output=True).stdout


def rng_hash(bot) -> str:
    return hashlib.sha256(bot.generator.get_state().cpu().numpy().tobytes()).hexdigest()


def cache_hash(cache) -> str:
    """Stable digest of every tensor leaf in the model's KV-cache pytree."""
    import torch

    leaves, spec = torch.utils._pytree.tree_flatten(cache)
    digest = hashlib.sha256(repr(spec).encode())
    for leaf in leaves:
        if torch.is_tensor(leaf):
            tensor = leaf.detach().cpu().contiguous()
            digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
            digest.update(tensor.view(torch.uint8).numpy().tobytes())
        else:
            digest.update(repr(leaf).encode())
    return digest.hexdigest()


def make_bot(module, weights: Path, seed: int, threads: int, *, selector: Path | None = None):
    if hasattr(module, "WEIGHTS"):
        module.WEIGHTS = weights.parent
    config = {"model": weights.name.removeprefix("Faynt-"), "device": "cpu",
              "threads": threads, "seed": seed}
    if selector is not None:
        config.update({"neutral2": "1", "selector": str(selector)})
    bot = module.Bot({"config": config, "port": 1, "opponent_port": 2})
    bot.cache = bot.model.init_cache(1, device=bot.device)
    return bot


def reset(bot, seed: int) -> None:
    bot.cache = bot.model.init_cache(1, device=bot.device)
    bot.generator.manual_seed(seed)
    bot.parser = None
    bot.last = None


def same_events(label: str, left, right) -> None:
    if left != right:
        raise AssertionError(f"{label}: physical controller events differ: {left!r} != {right!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-repo", type=Path, required=True)
    parser.add_argument("--public-checkout", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--positive-seeds", type=int, default=256)
    args = parser.parse_args()

    import torch

    repo = args.research_repo.resolve()
    public = args.public_checkout.resolve()
    weights = args.weights.resolve()
    selector_path = repo / "ops/mac/faynt_neutral2_override.py"
    installer_path = repo / "ops/mac/install_faynt_dolphin_neutral2.py"
    probe = load_module("neutral2_equivalence_probe_helpers",
                        repo / "ops/mac/faynt_dolphin_parity_probe.py")
    installer = load_module("neutral2_equivalence_installer", installer_path)

    with tempfile.TemporaryDirectory(prefix="neutral2-legacy-") as td:
        legacy_root = Path(td)
        bots = legacy_root / "melee_llm/bots"
        bots.mkdir(parents=True)
        for name in ("__init__.py", "bot_faynt.py"):
            (bots / name).write_bytes(git_blob(
                public, LEGACY_BASE, f"melee_llm/bots/{name}"))
        if installer.install(legacy_root, selector_path) != "installed":
            raise AssertionError("legacy adapter was not reconstructed")
        legacy_path = bots / "bot_faynt.py"
        legacy_module = load_module("neutral2_frozen_legacy_bot", legacy_path)

        public_bots = public / "melee_llm/bots"
        sys.path.insert(0, str(public_bots))
        try:
            public_faynt = importlib.import_module("bot_faynt")
            public_module = importlib.import_module("bot_neutral2")
        finally:
            sys.path.pop(0)
        public_faynt.WEIGHTS = weights.parent

        legacy = make_bot(legacy_module, weights, args.seed, args.threads,
                          selector=selector_path)
        delivered = make_bot(public_module, weights, args.seed, args.threads)

        last_capture = {}
        legacy_selector = legacy.neutral2_select

        def recording_selector(game, sampled, greedy, sampled_logp, greedy_logp):
            selected, reason = legacy_selector(
                game, sampled, greedy, sampled_logp, greedy_logp)
            last_capture.clear()
            last_capture.update({
                "reason": reason,
                "sampled": sampled.tolist(),
                "greedy": greedy.tolist(),
                "selected": selected.tolist(),
                "sampled_logp": float(sampled_logp),
                "greedy_logp": float(greedy_logp),
            })
            return selected, reason

        legacy.neutral2_select = recording_selector
        frame = type("Frame", (), {"frame": 0})()

        def act_pair(label: str, state, frame_number: int):
            legacy.parser = probe.FixedParser(state)
            delivered.parser = probe.FixedParser(state)
            frame.frame = frame_number
            left, right = probe.RecordingController(), probe.RecordingController()
            legacy.act(frame, left, False)
            delivered.act(frame, right, False)
            same_events(label, left.events, right.events)
            left_rng, right_rng = rng_hash(legacy), rng_hash(delivered)
            if left_rng != right_rng:
                raise AssertionError(f"{label}: RNG states differ")
            left_cache, right_cache = cache_hash(legacy.cache), cache_hash(delivered.cache)
            if left_cache != right_cache:
                raise AssertionError(f"{label}: KV-cache states differ")
            return {
                "label": label,
                "reason": last_capture["reason"],
                "events": left.events,
                "events_sha256": hashlib.sha256(json.dumps(
                    left.events, separators=(",", ":")).encode()).hexdigest(),
                "rng_sha256": left_rng,
                "kv_cache_sha256": left_cache,
            }

        ineligible_states = [
            ("airborne", probe.game(on_ground=False)),
            ("outside_center", probe.game(x=50.0)),
            ("high_percent", probe.game(percent=100)),
            ("self_below_floor", probe.game(y=-6.0)),
            ("rival_below_floor", probe.game(rival_y=-6.0)),
        ]
        abstentions = [act_pair(name, state, i)
                       for i, (name, state) in enumerate(ineligible_states)]
        if any(row["reason"] != "ineligible_context" for row in abstentions):
            raise AssertionError("an ineligible state did not abstain")

        eligible = probe.game(x=0.0, y=0.0, percent=30, on_ground=True, rival_y=0.0)
        eligible_abstention = None
        positive = None
        for seed in range(args.positive_seeds):
            reset(legacy, seed)
            reset(delivered, seed)
            row = act_pair(f"eligible_seed_{seed}", eligible, 1000 + seed)
            row.update({"seed": seed, **last_capture})
            if row["reason"] == "greedy_low_confidence":
                if row["sampled"] == row["selected"]:
                    raise AssertionError("positive intervention did not change the proposal")
                positive = row
                break
            if eligible_abstention is None:
                eligible_abstention = row
        if eligible_abstention is None or positive is None:
            raise AssertionError("probe needs both an eligible abstention and intervention")

        continuation = []
        for offset, (name, state) in enumerate((
                ("eligible_continuation", eligible),
                ("airborne_continuation", probe.game(on_ground=False)),
                ("eligible_return", eligible))):
            continuation.append(act_pair(name, state, 2000 + offset))

        payload = {
            "schema": "neutral2_delivered_vs_evaluated_real_weight_equivalence.v1",
            "public_base_commit": PUBLIC_BASE,
            "evaluated_wrapper_source_commit": LEGACY_BASE,
            "device": "cpu",
            "threads": args.threads,
            "torch": torch.__version__,
            "weights": str(weights.name),
            "abstentions": abstentions,
            "eligible_abstention": eligible_abstention,
            "positive_intervention": positive,
            "continuation_after_positive": continuation,
            "claims": {
                "exact_physical_action_parity": True,
                "exact_rng_state_parity_each_frame": True,
                "exact_kv_cache_parity_each_frame": True,
                "same_action_trajectory": True,
                "legacy_adapter_reconstructed_with_hash_gate": True,
                "no_dolphin_game_launched": True,
            },
            "sha256": {
                "delivery_patch": sha256(repo / "deliverables/neutral2_upstream/"
                                          "0001-feat-add-neutral2-bench-entrant.patch"),
                "public_bot_neutral2.py": sha256(public_bots / "bot_neutral2.py"),
                "public_bot_faynt.py": sha256(public_bots / "bot_faynt.py"),
                "legacy_installed_bot_faynt.py": sha256(legacy_path),
                "frozen_installer": sha256(installer_path),
                "frozen_selector": sha256(selector_path),
                "model.safetensors": sha256(weights / "model.safetensors"),
                "config.json": sha256(weights / "config.json"),
            },
        }
        encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded)
        print(encoded, end="")


if __name__ == "__main__":
    main()
