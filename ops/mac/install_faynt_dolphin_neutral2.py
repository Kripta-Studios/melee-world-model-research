"""Install the local-only Dolphin ``neutral2`` adapter into pinned melee-llm.

The installed wrapper imports the frozen selector from
``faynt_neutral2_override.py``.  It does not copy policy logic and it refuses
unknown upstream source hashes by default.  Use a disposable checkout for
verification; the confirmation runtime is intentionally not a target.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


UPSTREAM_SHA256 = {
    "__init__.py": "5c5e4b1ad017c9b7f333a97ba4daecc2e6f1706c24085d7df631e2481001d86f",
    "bot_faynt.py": "c1fb0826a7d63bcad0e2c9aca7d56efc69ad9abe2146b16a6fdc4827f61ac348",
}
MARKER = "FAYNT_DOLPHIN_NEUTRAL2_V1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label} anchor count is {count}, expected 1")
    return text.replace(old, new, 1)


def atomic_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".neutral2-tmp")
    temporary.write_text(text)
    temporary.replace(path)


def _validate_selector(selector: Path) -> None:
    required = ("def select_neutral2", "def _joint_logp", "class SelectorMetrics")
    source = selector.read_text() if selector.is_file() else ""
    if not all(anchor in source for anchor in required):
        raise RuntimeError(f"candidate selector has unexpected shape: {selector}")


def install(checkout: Path, selector: Path, *, enforce_upstream_hashes: bool = True) -> str:
    """Patch only the two Faynt wrapper files in ``checkout``."""
    _validate_selector(selector)
    bots = checkout / "melee_llm" / "bots"
    init_path, bot_path = bots / "__init__.py", bots / "bot_faynt.py"
    init, bot = init_path.read_text(), bot_path.read_text()
    if MARKER in init and MARKER in bot:
        return "already_installed"
    if MARKER in init or MARKER in bot:
        raise RuntimeError("partial neutral2 installation")
    if enforce_upstream_hashes:
        for path in (init_path, bot_path):
            if sha256(path) != UPSTREAM_SHA256[path.name]:
                raise RuntimeError(f"unexpected upstream hash for {path}")

    init_anchor = (
        '    bot, python, cwd = "faynt", VENDOR / "Faynt-Tournament/.venv/bin/python", '
        'VENDOR / "Faynt-Tournament"\n\n'
        '    def init_config(self):\n'
    )
    init_insert = (
        '    bot, python, cwd = "faynt", VENDOR / "Faynt-Tournament/.venv/bin/python", '
        'VENDOR / "Faynt-Tournament"\n\n'
        f'    # {MARKER}\n'
        '    def __init__(self, arg=None, **kw):\n'
        '        model, *opts = (arg or "").split(",")\n'
        '        super().__init__(model or None, **kw)\n'
        '        for option in opts:\n'
        '            key, sep, value = option.partition("=")\n'
        '            allowed = {"neutral2", "device", "threads", "seed", "metrics", "selector"}\n'
        '            if not sep or key not in allowed:\n'
        '                raise ValueError(f"unsupported Faynt option: {option}")\n'
        '            self.config[key] = int(value) if key in {"threads", "seed"} else value\n\n'
        '    def init_config(self):\n'
    )
    init = replace_once(init, init_anchor, init_insert, "Faynt class")

    bot = replace_once(
        bot,
        "from __future__ import annotations\n\nimport sys\nfrom pathlib import Path\n",
        "from __future__ import annotations\n\nimport atexit\nimport importlib.util\nimport json\n"
        "import sys\nfrom pathlib import Path\n",
        "bot imports",
    )
    init_state = '        self.parser = self.cache = None\n        self.own, self.last = bool(cfg.get("own")), None\n'
    selector_literal = repr(str(selector.resolve()))
    bot = replace_once(
        bot,
        init_state,
        init_state
        + f"        # {MARKER}\n"
        + '        neutral2 = cfg.get("neutral2")\n'
        + '        if neutral2 not in (None, "0", "1"):\n'
        + '            raise ValueError("neutral2 must be 0 or 1")\n'
        + '        self.neutral2_enabled = neutral2 == "1"\n'
        + f'        selector_path = Path(cfg.get("selector") or {selector_literal})\n'
        + '        spec = importlib.util.spec_from_file_location("faynt_dolphin_neutral2_selector", selector_path)\n'
        + '        selector = importlib.util.module_from_spec(spec)\n'
        + '        spec.loader.exec_module(selector)\n'
        + '        self.neutral2_select = selector.select_neutral2\n'
        + '        self.neutral2_joint_logp = selector._joint_logp\n'
        + '        self.neutral2_metrics = selector.SelectorMetrics()\n'
        + '        self.neutral2_metrics_path = Path(cfg["metrics"]) if cfg.get("metrics") else None\n'
        + '        if self.neutral2_enabled and self.neutral2_metrics_path:\n'
        + '            atexit.register(self._write_neutral2_metrics)\n',
        "Bot state",
    )
    info_anchor = '"available": self.available(), "steer": dict(self.steer)}\n'
    bot = replace_once(
        bot,
        info_anchor,
        '"available": self.available(), "neutral2": self.neutral2_enabled, "steer": dict(self.steer)}\n\n'
        '    def _write_neutral2_metrics(self):\n'
        '        if not self.neutral2_enabled or not self.neutral2_metrics_path:\n'
        '            return\n'
        '        self.neutral2_metrics_path.parent.mkdir(parents=True, exist_ok=True)\n'
        '        payload = {"schema": "faynt_dolphin_neutral2_metrics.v1", "mode": "neutral2",\n'
        '                   "margin_nats": 2.0, **self.neutral2_metrics.summary()}\n'
        '        self.neutral2_metrics_path.write_text(\n'
        '            json.dumps(payload, indent=2, sort_keys=True) + "\\n")\n',
        "Bot info",
    )
    action_anchor = (
        '        c = out.controller.as_packed_tensor().reshape(-1).tolist()  '
        '# main x/y, c x/y, shoulder, A B X Y Z L R D_UP\n'
    )
    bot = replace_once(
        bot,
        action_anchor,
        '        proposal = out.controller.as_packed_tensor().reshape(-1).detach().cpu().numpy()\n'
        '        if self.neutral2_enabled:\n'
        '            greedy = self.model.policy.controller_head(out.hidden_states, current)\n'
        '            greedy_proposal = (greedy.controller_state.as_packed_tensor()\n'
        '                               .reshape(-1).float().cpu().numpy())\n'
        '            sampled_logp = float(self.neutral2_joint_logp(out)[0])\n'
        '            greedy_logp = float(self.neutral2_joint_logp(greedy)[0])\n'
        '            proposal, reason = self.neutral2_select(\n'
        '                game, proposal, greedy_proposal, sampled_logp, greedy_logp)\n'
        '            self.neutral2_metrics.observe(reason, sampled_logp, greedy_logp)\n'
        '        c = proposal.tolist()  # main x/y, c x/y, shoulder, A B X Y Z L R D_UP\n',
        "controller proposal",
    )
    atomic_text(init_path, init)
    atomic_text(bot_path, bot)
    return "installed"


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True,
                        help="disposable pinned melee-llm checkout")
    parser.add_argument("--selector", type=Path,
                        default=repo / "ops/mac/faynt_neutral2_override.py")
    parser.add_argument("--no-hash-gate", action="store_true",
                        help="tests only; never use for a real checkout")
    args = parser.parse_args()
    status = install(args.checkout, args.selector,
                     enforce_upstream_hashes=not args.no_hash_gate)
    print(status)
    for name in ("__init__.py", "bot_faynt.py"):
        path = args.checkout / "melee_llm" / "bots" / name
        print(sha256(path), path)


if __name__ == "__main__":
    main()
