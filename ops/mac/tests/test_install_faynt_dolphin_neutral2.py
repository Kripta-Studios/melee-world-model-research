import importlib.util
import tempfile
from pathlib import Path

import pytest


MODULE = Path(__file__).parents[1] / "install_faynt_dolphin_neutral2.py"
PATCH_CONTEXT_NOTICE = Path(__file__).parents[2] / "PATCH_ANCHORS_NOTICE.md"


def load_module():
    spec = importlib.util.spec_from_file_location("install_faynt_dolphin_neutral2", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_publication_notice_pins_and_quantifies_upstream_context():
    notice = PATCH_CONTEXT_NOTICE.read_text(encoding="utf-8")
    assert "ef8ff4ac180722a63bc623c90b3e0f57395bb0d6" in notice
    for exact_extent in (
        "134 bytes; 3 physical lines, 2 nonblank",
        "72 bytes; 4 physical lines, 3 nonblank",
        "97 bytes; 2 physical lines, 2 nonblank",
        "58 bytes; 1 physical line, 1 nonblank",
        "116 bytes; 1 physical line, 1 nonblank",
    ):
        assert exact_extent in notice


def fixture(root: Path) -> Path:
    bots = root / "melee_llm" / "bots"
    bots.mkdir(parents=True)
    (bots / "__init__.py").write_text(
        'class Faynt(BotAgent):\n'
        '    bot, python, cwd = "faynt", VENDOR / "Faynt-Tournament/.venv/bin/python", VENDOR / "Faynt-Tournament"\n\n'
        '    def init_config(self):\n'
        '        return {"model": self.arg or "10M-Arena", **self.config}\n'
    )
    (bots / "bot_faynt.py").write_text(
        'from __future__ import annotations\n\nimport sys\nfrom pathlib import Path\n\n'
        'class Bot:\n'
        '    def __init__(self, init):\n'
        '        cfg = init["config"]\n'
        '        self.parser = self.cache = None\n'
        '        self.own, self.last = bool(cfg.get("own")), None\n\n'
        '    def info(self):\n'
        '        return {"available": self.available(), "steer": dict(self.steer)}\n\n'
        '    def act(self):\n'
        '        out = self.step(game_state_t=state, controller_t=current, cache=self.cache,\n'
        '                        reset_mask=reset_mask, temperature=self.steer["temperature"], generator=self.generator)\n'
        '        self.cache = out.cache\n'
        '        c = out.controller.as_packed_tensor().reshape(-1).tolist()  # main x/y, c x/y, shoulder, A B X Y Z L R D_UP\n'
        '        self.last = controller_of(c)\n'
    )
    return bots


def selector(root: Path) -> Path:
    path = root / "selector.py"
    path.write_text(
        "def select_neutral2(*args): return args[1], 'ineligible_context'\n"
        "def _joint_logp(out): return [0.0]\n"
        "class SelectorMetrics:\n"
        "    def observe(self, *args): pass\n"
        "    def summary(self): return {'frames': 0}\n"
    )
    return path


def test_install_reuses_candidate_selector_and_is_idempotent():
    module = load_module()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bots = fixture(root)
        first = module.install(root, selector(root), enforce_upstream_hashes=False)
        second = module.install(root, selector(root), enforce_upstream_hashes=False)
        init = (bots / "__init__.py").read_text()
        bot = (bots / "bot_faynt.py").read_text()

        assert first == "installed"
        assert second == "already_installed"
        assert '"neutral2", "device", "threads", "seed", "metrics", "selector"' in init
        assert "selector.select_neutral2" in bot
        assert "selector._joint_logp" in bot
        assert "selector.SelectorMetrics" in bot
        assert "def select_neutral2" not in bot


def test_patch_keeps_temperature_one_sample_as_proposal_and_selects_before_controller_of():
    module = load_module()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bots = fixture(root)
        module.install(root, selector(root), enforce_upstream_hashes=False)
        bot = (bots / "bot_faynt.py").read_text()

        sample = "proposal = out.controller.as_packed_tensor().reshape(-1).detach().cpu().numpy()"
        choose = "proposal, reason = self.neutral2_select"
        apply = "c = proposal.tolist()"
        assert bot.index(sample) < bot.index(choose) < bot.index(apply) < bot.index("self.last = controller_of(c)")
        assert 'temperature=self.steer["temperature"], generator=self.generator' in bot


def test_unknown_checkout_or_selector_shape_fails_closed():
    module = load_module()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bots = fixture(root)
        bad_selector = root / "bad.py"
        bad_selector.write_text("pass\n")
        with pytest.raises(RuntimeError, match="candidate selector"):
            module.install(root, bad_selector, enforce_upstream_hashes=False)

        (bots / "__init__.py").write_text("unexpected\n")
        with pytest.raises(RuntimeError, match="anchor"):
            module.install(root, selector(root), enforce_upstream_hashes=False)
