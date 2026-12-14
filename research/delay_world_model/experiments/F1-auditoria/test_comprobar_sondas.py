"""Positive and adversarial checks of the secondary arithmetic audit."""
import unittest
import numpy as np

import comprobar_sondas as c


class SyntheticChecks(unittest.TestCase):
    def test_paired_draws(self):
        draws = c.weights()
        original = np.arange(c.N)
        reference = np.random.default_rng(0).integers(c.N, size=(c.R, c.N))
        np.testing.assert_array_equal(draws[1:] @ original, original[reference].sum(1))
        np.testing.assert_array_equal(draws[0], np.ones(c.N))

    def test_dependency_among_views(self):
        v = np.ones((c.N, 2), dtype=np.float64) * 16
        fields = {k: v.copy() for k in c.CATS}
        fields["other"] = np.zeros_like(v)
        c.validate_group(fields, True)
        for k, item in (("other", v), ("n", v[:, 0]), ("n", v - 1),
                        ("correct", v - .5), ("correct_known", v + 1), ("base_loss", -v)):
            with self.subTest(field=k), self.assertRaises(ValueError):
                c.validate_group(dict(fields, **{k: item}), True)

    def test_corrupted_bound_and_count(self):
        x = np.arange(c.R + 1, dtype=float)
        x[17:30] = np.nan
        out = c.interval(x)
        self.assertEqual((out["valid"], out["undefined"]), (c.R - 13, 13))
        np.testing.assert_allclose(out["ci95"], np.nanpercentile(x[1:], [2.5, 97.5]))
        self.assertEqual(c.reproduce({"s": x}, {"s": out}, "check"), 1)
        for changed in (dict(out, value=1), dict(out, ci95=[1., 2.]), dict(out, valid=c.R),
                        dict(out, undefined=None), dict(out, ci95=out["ci95"][:1])):
            with self.assertRaises(ValueError):
                c.reproduce({"s": x}, {"s": changed}, "changed")

    def test_unavailable_skill(self):
        x = np.ones(c.R + 1)
        s = c.scores(dict(loss=x, base_loss=0*x, n=x, shifted=x, shifted2=x, abs_error=x), False)
        for k in ("skill", "r2"):
            self.assertEqual(c.interval(s[k]), dict(value=None, ci95=None, valid=0, undefined=c.R))
        np.testing.assert_array_equal(s["rmse"], x)

    def test_margin_leaving_out_one_game(self):
        diffs = np.zeros(c.N)
        diffs[4], diffs[-1] = -3, 5
        report = c.margin(diffs)
        self.assertEqual((report["more"], report["same"], report["fewer"]), (1, 126, 1))
        self.assertAlmostEqual(report["pp"], 100 * 2 / 12288)
        reference = [100 * np.delete(diffs, i).sum() / (127 * 96) for i in range(128)]
        np.testing.assert_allclose(report["leave_one_game_out_pp"], [min(reference), max(reference)])

    def test_train_overlap_and_missing_cell(self):
        q = dict(design=dict(bootstrap=dict(confidence=.95, replicates=c.R, seed=0, unit="game"),
                             standardize="train_only", anchors_per_game=16), replicates=c.R,
                 estimate="game percentile paired", models=c.NAMES, controls={n:c.control(n) for n in c.NAMES},
                 classes=c.KEYS, table=range(2160), seed_means=range(360), contrasts=range(1080))
        for field, part, first, n, seed in (("train", "rpar_train", 0, 512, 0),
                                            ("validation", "val_a", 512, 128, 20261212)):
            q[field] = dict(games=n, split=part, seed=seed, observations=n*32, anchors=n*16,
                            game_sha1=[f"{i:040x}" for i in range(first, first+n)])
        c.panel(q)
        with self.assertRaises(ValueError):
            c.panel(dict(q, contrasts=range(1079)))
        with self.assertRaises(ValueError):
            c.panel(dict(q, controls=dict(q["controls"], inv64_s0="rnd128_s0")))
        q["validation"]["game_sha1"][0] = q["train"]["game_sha1"][0]
        with self.assertRaises(ValueError):
            c.panel(q)


if __name__ == "__main__":
    unittest.main(verbosity=2)
