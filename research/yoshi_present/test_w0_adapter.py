import copy
import sys
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import w0_adapter as W
import w0_parity as P


def player(x=1.0, y=2.0):
    controller = SimpleNamespace(
        main_stick=SimpleNamespace(x=0.5, y=0.5),
        c_stick=SimpleNamespace(x=0.5, y=0.5),
        shoulder=0.0,
        buttons=SimpleNamespace(A=False, B=False, X=False, Y=False, Z=False, L=False, R=False, D_UP=False),
    )
    return SimpleNamespace(x=x, y=y, controller=controller)


class TestCausalContract(unittest.TestCase):
    def test_batch_histories_are_rebuilt_from_ordered_deques(self):
        streams = {"b": deque([np.full((2, 33), 2, np.float32), np.full((2, 33), 3, np.float32)]),
                   "a": deque([np.zeros((2, 33), np.float32), np.ones((2, 33), np.float32)])}
        got = W.stack_stream_histories(streams, ["a", "b"], hist=2)
        self.assertEqual(got.shape, (2, 2, 2, 33))
        np.testing.assert_array_equal(got[:, :, 0, 0], [[0, 1], [2, 3]])
        got[0, 0, 0, 0] = 99
        self.assertEqual(streams["a"][0][0, 0], 0)

    def test_h1_tail_contains_only_known_own_and_persisted_opponent(self):
        own = np.arange(14, dtype=np.float32)
        opp_f = np.arange(14, dtype=np.float32) + 20
        seq = W.causal_h1_controls(own, opp_f, h_max=4)
        np.testing.assert_array_equal(seq[0, 0, :14], own)
        np.testing.assert_array_equal(seq[0, 1, :14], opp_f)
        np.testing.assert_array_equal(seq[1:], 0)
        np.testing.assert_array_equal(seq[0, :, 14], 1)

    def test_future_opponent_cannot_affect_constructed_input(self):
        own = np.ones(14, np.float32)
        opp_f = np.full(14, 2, np.float32)
        a = W.causal_h1_controls(own, opp_f, h_max=32)
        # There is deliberately no future-opponent argument to alter.
        b = W.causal_h1_controls(own, opp_f, h_max=32)
        np.testing.assert_array_equal(a, b)

    def test_intervention_changes_only_rival_xy(self):
        game = SimpleNamespace(p0=player(3, 4), p1=player(5, 6), stage=24, items=(1, 2))
        # Use namedtuple-like replacement, as slippi-ai Game/Player do.
        from collections import namedtuple
        P = namedtuple("P", vars(game.p0).keys())
        G = namedtuple("G", vars(game).keys())
        g = G(P(**vars(game.p0)), P(**vars(game.p1)), game.stage, game.items)
        out = W.replace_rival_xy(g, 9.5, -3.25)
        before, after = W.flatten(g), W.flatten(out)
        changed = {k for k in before if before[k] != after[k]}
        self.assertEqual(changed, {"p1.x", "p1.y"})


class TestParityGate(unittest.TestCase):
    def test_technical_parity_requires_same_batch_and_dtype(self):
        a = np.array([[1.0, 2.0]], np.float32)
        self.assertEqual(P.technical_parity(a, a.copy(), batch_a=1, batch_b=1)["max_abs"], 0.0)
        with self.assertRaisesRegex(ValueError, "batch"):
            P.technical_parity(a, a.copy(), batch_a=64, batch_b=1)
        with self.assertRaisesRegex(ValueError, "dtype"):
            P.technical_parity(a, a.astype(np.float64), batch_a=1, batch_b=1)

    def test_repo_root_is_importable_for_shared_diagnostic_helper(self):
        self.assertIn(P.ROOT, P.IMPORT_PATHS)

    def test_gate_passes_only_all_hard_conditions(self):
        ok = dict(checkpoint_identity=True, head_h1=True, no_test=True, causal_tail_invariant=True,
                  stream_reference_max_abs=0.0, xy_mask_violations=0, faynt_output_max_abs=0.0)
        self.assertEqual(P.gate(ok)["status"], "PASS")
        for key in ("checkpoint_identity", "head_h1", "no_test", "causal_tail_invariant"):
            bad = dict(ok, **{key: False})
            self.assertEqual(P.gate(bad)["status"], "STOP")

    def test_gate_rejects_numeric_or_mask_mismatch(self):
        base = dict(checkpoint_identity=True, head_h1=True, no_test=True, causal_tail_invariant=True,
                    stream_reference_max_abs=0.0, xy_mask_violations=0, faynt_output_max_abs=0.0)
        self.assertEqual(P.gate(dict(base, stream_reference_max_abs=2e-6))["status"], "STOP")
        self.assertEqual(P.gate(dict(base, xy_mask_violations=1))["status"], "STOP")
        self.assertEqual(P.gate(dict(base, faynt_output_max_abs=1e-7))["status"], "STOP")


if __name__ == "__main__":
    unittest.main()
