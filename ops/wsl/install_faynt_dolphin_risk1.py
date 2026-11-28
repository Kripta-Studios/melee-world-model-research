"""Install the local-only Dolphin risk1 adapter into a pinned melee-llm checkout.

The selector itself is not copied: the bot subprocess loads ``select_risk1``
from ``ops/wsl/faynt_tactical_override.py``.  The installer fails closed if
the checkout has drifted from the audited upstream files.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


UPSTREAM_SHA256 = {
    "__init__.py": "5c5e4b1ad017c9b7f333a97ba4daecc2e6f1706c24085d7df631e2481001d86f",
    "bot_faynt.py": "c1fb0826a7d63bcad0e2c9aca7d56efc69ad9abe2146b16a6fdc4827f61ac348",
}
MARKER = "FAYNT_DOLPHIN_RISK1_V1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"{label} anchor count is {text.count(old)}, expected 1")
    return text.replace(old, new, 1)


def atomic_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".risk1-tmp")
    tmp.write_text(text)
    tmp.replace(path)


def install(checkout: Path, selector: Path, *, enforce_upstream_hashes: bool = True) -> str:
    bots = checkout / "melee_llm" / "bots"
    init_path, bot_path = bots / "__init__.py", bots / "bot_faynt.py"
    if not selector.is_file() or "def select_risk1" not in selector.read_text():
        raise RuntimeError(f"selector missing select_risk1: {selector}")
    init, bot = init_path.read_text(), bot_path.read_text()
    if MARKER in init and MARKER in bot:
        return "already_installed"
    if MARKER in init or MARKER in bot:
        raise RuntimeError("partial risk1 installation")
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
        '            allowed = {"tactical", "device", "threads", "seed", "metrics", "selector"}\n'
        '            if not sep or key not in allowed:\n'
        '                raise ValueError(f"unsupported Faynt option: {option}")\n'
        '            self.config[key] = int(value) if key in {"threads", "seed"} else value\n\n'
        '    def init_config(self):\n'
    )
    init = replace_once(init, init_anchor, init_insert, "Faynt class")

    bot = replace_once(
        bot,
        "from __future__ import annotations\n\nimport sys\nfrom pathlib import Path\n",
        "from __future__ import annotations\n\nimport atexit\nfrom collections import Counter\n"
        "import importlib.util\nimport json\nimport sys\nfrom pathlib import Path\n",
        "bot imports",
    )
    init_state = '        self.parser = self.cache = None\n        self.own, self.last = bool(cfg.get("own")), None\n'
    selector_literal = repr(str(selector.resolve()))
    bot = replace_once(
        bot,
        init_state,
        init_state
        + f"        # {MARKER}\n"
        + '        self.tactical = cfg.get("tactical")\n'
        + '        if self.tactical not in (None, "risk1"):\n'
        + '            raise ValueError(f"unsupported tactical selector: {self.tactical}")\n'
        + f"        selector_path = Path(cfg.get(\"selector\") or {selector_literal})\n"
        + '        self.risk1 = None\n'
        + '        if self.tactical:\n'
        + '            spec = importlib.util.spec_from_file_location("faynt_dolphin_selector", selector_path)\n'
        + '            selector = importlib.util.module_from_spec(spec)\n'
        + '            spec.loader.exec_module(selector)\n'
        + '            self.risk1 = selector.select_risk1\n'
        + '        self.tactical_frames, self.tactical_reasons = 0, Counter()\n'
        + '        self.metrics = Path(cfg["metrics"]) if cfg.get("metrics") else None\n'
        + '        if self.metrics:\n'
        + '            atexit.register(self._write_metrics)\n',
        "Bot state",
    )
    info_anchor = '"available": self.available(), "steer": dict(self.steer)}\n'
    bot = replace_once(
        bot,
        info_anchor,
        '"available": self.available(), "tactical": self.tactical, "steer": dict(self.steer)}\n\n'
        '    def _write_metrics(self):\n'
        '        if not self.metrics or not self.tactical:\n'
        '            return\n'
        '        self.metrics.parent.mkdir(parents=True, exist_ok=True)\n'
        '        payload = {"schema": "faynt_dolphin_tactical_metrics.v1", "mode": self.tactical,\n'
        '                   "frames": self.tactical_frames,\n'
        '                   "reasons": dict(sorted(self.tactical_reasons.items()))}\n'
        '        self.metrics.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\\n")\n',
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
        '        if self.tactical == "risk1":\n'
        '            proposal, reason = self.risk1(game, proposal)\n'
        '            self.tactical_frames += 1\n'
        '            self.tactical_reasons[reason] += 1\n'
        '        c = proposal.tolist()  # main x/y, c x/y, shoulder, A B X Y Z L R D_UP\n',
        "controller proposal",
    )
    atomic_text(init_path, init)
    atomic_text(bot_path, bot)
    return "installed"


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path.home() / "projects/ai/melee-llm")
    parser.add_argument("--selector", type=Path, default=repo / "ops/wsl/faynt_tactical_override.py")
    parser.add_argument("--no-hash-gate", action="store_true", help="tests only; never use for the real checkout")
    args = parser.parse_args()
    status = install(args.checkout, args.selector, enforce_upstream_hashes=not args.no_hash_gate)
    print(status)
    for name in ("__init__.py", "bot_faynt.py"):
        path = args.checkout / "melee_llm/bots" / name
        print(sha256(path), path)


if __name__ == "__main__":
    main()
