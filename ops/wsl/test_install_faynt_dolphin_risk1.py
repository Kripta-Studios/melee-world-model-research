import importlib.util
import tempfile
import unittest
from pathlib import Path


MODULE = Path(__file__).with_name("install_faynt_dolphin_risk1.py")


class InstallerTest(unittest.TestCase):
    def load(self):
        spec = importlib.util.spec_from_file_location("install_faynt_dolphin_risk1", MODULE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def fixture(self, root):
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
            '        self.cache = out.cache\n'
            '        c = out.controller.as_packed_tensor().reshape(-1).tolist()  # main x/y, c x/y, shoulder, A B X Y Z L R D_UP\n'
            '        self.last = controller_of(c)\n'
        )
        return bots

    def test_install_reuses_repository_selector_and_is_idempotent(self):
        module = self.load()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bots = self.fixture(root)
            selector = root / "selector.py"
            selector.write_text("def select_risk1(game, proposal): return proposal, 'unchanged'\n")
            first = module.install(root, selector, enforce_upstream_hashes=False)
            second = module.install(root, selector, enforce_upstream_hashes=False)
            init = (bots / "__init__.py").read_text()
            bot = (bots / "bot_faynt.py").read_text()
            self.assertEqual(first, "installed")
            self.assertEqual(second, "already_installed")
            self.assertIn('"tactical", "device", "threads", "seed", "metrics", "selector"', init)
            self.assertIn("spec_from_file_location", bot)
            self.assertIn("selector.select_risk1", bot)
            self.assertNotIn("def select_risk1", bot)

    def test_unknown_checkout_shape_fails_closed(self):
        module = self.load()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bots = self.fixture(root)
            (bots / "__init__.py").write_text("unexpected\n")
            selector = root / "selector.py"
            selector.write_text("def select_risk1(game, proposal): return proposal, 'unchanged'\n")
            with self.assertRaisesRegex(RuntimeError, "anchor"):
                module.install(root, selector, enforce_upstream_hashes=False)


if __name__ == "__main__":
    unittest.main()
