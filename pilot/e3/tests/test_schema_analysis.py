"""Pruebas del validador de filas y de los casos límite del análisis (T-07). Datos sintéticos.

  python -X utf8 -m unittest discover -s pilot/e3/tests -p "test_*.py" -v
"""
from __future__ import annotations

import ast
import copy
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import analysis as A  # noqa: E402
import schema as S  # noqa: E402
import synth  # noqa: E402

CFG = A.load_config()
B = 400


def rng(s=0):
    return np.random.default_rng(s)


class TestSchema(unittest.TestCase):
    def good(self):
        return synth.valid_rows("A0", "a_own", 4, "phillip:plat", 2, rng())[0]

    def test_valid_row(self):
        self.assertEqual(S.validate_row(self.good()), [])

    def assertRejected(self, row, frag):
        errs = S.validate_row(row)
        self.assertTrue(any(frag in e for e in errs), (frag, errs))

    def test_rejections(self):
        cases = [
            (lambda r: r.pop("stage"), "falta el campo stage"),
            (lambda r: r.update(extra=1), "campo desconocido"),
            (lambda r: r.update(game_index="3"), "game_index: tipo"),
            (lambda r: r.update(own=1), "own: tipo"),
            (lambda r: r.update(arm="b_magic"), "arm: valor no admitido"),
            (lambda r: r.update(stage="FLAT_ZONE"), "stage: valor no admitido"),
            (lambda r: r.update(pair_id=r["pair_id"] + 1), "pair_id"),
            (lambda r: r.update(stock_margin=r["stock_margin"] + 1), "stock_margin"),
            (lambda r: r.update(a_port=3), "a_port"),
            (lambda r: r.update(own=False), "a_own exige own"),
            (lambda r: r.update(score=0.25), "score debe"),
            (lambda r: r.update(stocks_a=5, stock_margin=5 - r["stocks_b"]), "stocks_a fuera"),
            (lambda r: r.update(percent_a=float("nan")), "percent_a: tipo"),
            (lambda r: r.update(weights=None), "weights no admite null"),
            (lambda r: r.update(ereal_mismatch_frames=0), "solo existe en e_real"),
            (lambda r: r.update(k_rule="R1"), "k_rule sin K"),
            (lambda r: r.update(missed_pct=120.0), "missed_pct > 100"),
        ]
        for mutate, frag in cases:
            r = self.good()
            mutate(r)
            self.assertRejected(r, frag)

    def test_score_must_follow_farm_tiebreak(self):
        r = self.good()
        r.update(stocks_a=2, stocks_b=2, stock_margin=0, percent_a=50.0, percent_b=20.0, score=1.0)
        self.assertRejected(r, "score incoherente")
        r["score"] = 0.0
        self.assertEqual(S.validate_row(r), [])
        r.update(percent_a=20.0, score=0.5)
        self.assertEqual(S.validate_row(r), [])

    def test_failed_game_may_lack_outcome(self):
        r = self.good()
        r.update(status="void", score=None, stocks_a=None, stocks_b=None, stock_margin=None, percent_a=None,
                 percent_b=None, frames=None, timeout=None)
        self.assertEqual(S.validate_row(r), [])
        r["status"] = "ok"
        self.assertTrue(S.validate_row(r))

    def test_arm_specific_rules(self):
        r = synth.valid_rows("A1", "e_real", 4, "phillip:plat", 1, rng())[0]
        self.assertEqual(S.validate_row(r), [])
        r["ereal_mismatch_frames"] = None
        self.assertRejected(r, "e_real exige")
        d = synth.valid_rows("A0", "d", 4, "phillip:plat", 1, rng())[0]
        self.assertRejected(d, "arm d exige delay_D = 0")

    def test_dataset_rules_and_broken_pairs(self):
        rows = synth.valid_rows("A0", "a", 0, "phillip:plat", 8, rng())
        info = S.validate_rows(rows)
        self.assertEqual(info["broken_pairs"], [])
        del rows[3]                                         # par 1 sin compañero
        rows[4]["a_port"] = rows[5]["a_port"]               # par 2 con el mismo puerto
        rows[6]["stage"] = "BATTLEFIELD" if rows[6]["stage"] != "BATTLEFIELD" else "DREAMLAND"   # par 3
        info = S.validate_rows(rows)
        self.assertEqual(sorted(b["reason"] for b in info["broken_pairs"]),
                         ["escenarios distintos", "mismo puerto", "sin compañero"])
        dup = rows + [dict(rows[0])]
        with self.assertRaises(S.SchemaError):
            S.validate_rows(dup)
        bad_seed = [dict(r) for r in rows]
        bad_seed[2]["seed"] += 1
        with self.assertRaises(S.SchemaError):
            S.validate_rows(bad_seed)
        mixed = [dict(r) for r in rows]
        mixed[1]["b_spec"] = "phillip:gm"
        with self.assertRaises(S.SchemaError):
            S.validate_rows(mixed)


def a0_rows(seed=0, wins=None, n_crit=48, drop=0):
    """Diseño de A0 completo (7 D × 2 brazos × 3 rivales × 48) con filas válidas."""
    g = rng(seed)
    rows = []
    for D in CFG["A0"]["delays"]:
        for arm in CFG["A0"]["arms"]:
            for riv in CFG["A0"]["rivals"]:
                n = n_crit if (arm, D, riv) == ("a_own", 4, "phillip:plat") else 48
                rs = synth.valid_rows("A0", arm, D, riv, n, g, mu=1.0 if (arm == "a" and D == 0) else -0.5,
                                      run_id=f"{arm}{D}{riv}")
                if (arm, D, riv) == ("a_own", 4, "phillip:plat"):
                    if wins is not None:
                        synth.set_wins(rs, wins)
                    rs = rs[drop:]
                rows += rs
    return rows


class TestA0(unittest.TestCase):
    def test_criterion_200(self):
        for wins, status, npc in ((24, "cumple", 200), (23, "no_cumple", 48)):
            res = A.run_stage(a0_rows(wins=wins), "A0", CFG, B=B)
            self.assertEqual(res["criterion_200"]["status"], status)
            self.assertEqual(res["criterion_200"]["n_per_cell"], npc)

    def test_incomplete_cell_is_not_evaluable(self):
        res = A.run_stage(a0_rows(wins=30, drop=1), "A0", CFG, B=B)
        self.assertEqual(res["criterion_200"]["status"], "no_evaluable")
        self.assertIsNone(res["criterion_200"]["n_per_cell"])
        self.assertEqual(res["validation"]["broken_pairs"], 1)

    def test_failed_games_do_not_count(self):
        rows = a0_rows(wins=24)
        cell = A.select(rows, arm="a_own", delay_D=4, b_spec="phillip:plat")
        cell[0].update(status="error", score=None, stocks_a=None, stocks_b=None, stock_margin=None,
                       percent_a=None, percent_b=None, frames=None, timeout=None)
        res = A.run_stage(rows, "A0", CFG, B=B)
        self.assertEqual(res["criterion_200"]["status"], "no_evaluable")
        self.assertTrue(res["operational"]["A0|a_own"]["fail_rate"] > 0)

    def test_S1_detects_cost_of_delay(self):
        res = A.run_stage(a0_rows(), "A0", CFG, B=B)
        self.assertFalse(res["S1"]["stop"])               # d (μ = 1) frente a a′ (μ = −0,5)

    def test_threshold_comes_from_config(self):
        cfg = copy.deepcopy(CFG)
        cfg["A0"]["criterion_200"]["min_wins"] = 30
        res = A.run_stage(a0_rows(wins=24), "A0", cfg, B=B)
        self.assertEqual(res["criterion_200"]["status"], "no_cumple")


def a1_rows(n_cell=48, effect=0.0, seed=1, ties=False, fail_arm=None, gate=True, concordance=1.0):
    g = rng(seed)
    rows = []
    c = CFG["A1"]
    for D in c["delays"]:
        for riv in c["family_rivals"] + c["descriptive_rivals"]:
            for arm in [c["control_arm"]] + c["treatment_arms"]:
                mu = effect if arm == "b_exact_persist" and D == 4 else 0.0
                rs = synth.valid_rows("A1", arm, D, riv, n_cell, g, mu=mu, run_id=f"{arm}{D}{riv}")
                if ties:
                    for r in rs:
                        r.update(stocks_a=2, stocks_b=2, stock_margin=0, percent_a=40.0, percent_b=40.0,
                                 score=0.5, timeout=True)
                if arm == fail_arm:
                    for r in rs[:10]:                 # 10/200 = 5 % > 2 %
                        r.update(status="error", score=None, stocks_a=None, stocks_b=None, stock_margin=None,
                                 percent_a=None, percent_b=None, frames=None, timeout=None)
                rows += rs
            if gate and riv in c["family_rivals"]:
                # E-real ≡ d por construcción: mismos resultados que la referencia d (misma semilla)
                rows += synth.valid_rows("A1", "e_real", D, riv, 48, rng(100 + len(riv)), run_id=f"er{D}{riv}",
                                         **({"cmd_concordance": concordance} if concordance is not None else {}))
    for riv in c["family_rivals"]:
        rows += synth.valid_rows("A0", "a", 0, riv, 48, rng(100 + len(riv)), run_id=f"d{riv}")
    return rows


class TestA1(unittest.TestCase):
    def test_large_effect_passes(self):
        res = A.run_stage(a1_rows(effect=2.0), "A1", CFG, B=B)
        self.assertEqual(res["harness_gate"]["status"], "pasa")
        self.assertEqual(res["verdict"], "pasa")
        self.assertTrue(res["contrasts"][0]["reject_margin"])

    def test_no_effect_with_48_is_inconclusive_not_kill(self):
        res = A.run_stage(a1_rows(ties=True), "A1", CFG, B=B)
        self.assertEqual(res["verdict"], "inconcluso")
        ct = res["contrasts"][0]
        self.assertEqual(ct["margin"]["delta"], 0.0)
        self.assertEqual(ct["p_sup"], 0.5)                           # empates: P(X > Y) = 0,5
        self.assertEqual(ct["victory"]["x1"], 0)                     # el empate no es victoria
        self.assertGreater(ct["p_margin"], 0.5)

    def test_kill_requires_200_per_cell(self):
        res = A.run_stage(a1_rows(n_cell=200, ties=True), "A1", CFG, B=B)
        self.assertEqual(res["verdict"], "muerte")

    def test_invalid_arm_blocks_kill_and_rejections(self):
        res = A.run_stage(a1_rows(n_cell=200, ties=True, fail_arm="b_exact_imit"), "A1", CFG, B=B)
        self.assertTrue(res["operational"]["A1|b_exact_imit"]["invalid"])
        self.assertEqual(res["verdict"], "inconcluso")
        self.assertTrue(all(c["p_margin"] is None for c in res["contrasts"] if c["name"].startswith("b_exact_imit")))

    def test_harness_gate_states(self):
        self.assertEqual(A.run_stage(a1_rows(effect=2.0, concordance=None), "A1", CFG, B=B)["verdict"],
                         "no_interpretable")
        self.assertEqual(A.run_stage(a1_rows(effect=2.0, concordance=0.9), "A1", CFG, B=B)["harness_gate"]["status"],
                         "falla")
        rows = a1_rows(effect=2.0)
        A.select(rows, arm="e_real")[0]["ereal_mismatch_frames"] = 3
        self.assertEqual(A.run_stage(rows, "A1", CFG, B=B)["harness_gate"]["status"], "falla")
        self.assertEqual(A.run_stage(a1_rows(gate=False), "A1", CFG, B=B)["harness_gate"]["status"], "incompleta")


class TestPrimitives(unittest.TestCase):
    def test_holm_ties_and_none(self):
        h = A.holm([0.01, 0.01, 0.01, None], 0.05)
        self.assertEqual(h["reject"], [True, True, True, False])
        h = A.holm([0.02, 0.02], 0.03)                        # 0,02 > 0,03/2: no se rechaza ninguna
        self.assertEqual(h["reject"], [False, False])
        h = A.holm([0.001, 0.04, 0.02], 0.05)
        self.assertEqual(h["reject"], [True, True, True])
        self.assertEqual(A.holm([0.001, 0.2, 0.03], 0.05)["reject"], [True, False, False])

    def test_one_block_strata_and_missing_strata(self):
        T = synth.valid_rows("A1", "b_exact_persist", 4, "phillip:plat", 2, rng())    # un solo par
        Ct = synth.valid_rows("A1", "a_own", 4, "phillip:plat", 4, rng(1))
        ct = A.contrast(T, Ct, "stock_margin", CFG, rng(), B)
        self.assertEqual(ct["one_block_strata"], 1)
        self.assertEqual(len(ct["strata_missing"]), 1)        # Ct tiene un escenario más
        empty = A.contrast([], Ct, "stock_margin", CFG, rng(), B)
        self.assertIsNone(empty["delta"])

    def test_rao_wu_variance_is_unbiased(self):
        """Con 4 bloques por estrato, la varianza bootstrap de Rao-Wu ≈ la teórica; la ingenua, 3/4."""
        g = rng(5)
        rows = synth.normal_rows("A1", "a_own", 4, "phillip:plat", 48, 0.0, 2.0, g)
        grp = A.Group(rows, "stock_margin", CFG["metrics"]["macro_strata"])
        su = {s: v for s, v in grp.strata.items()}
        theo = np.mean([np.var(v[0] / v[1], ddof=1) / len(v[0]) for v in su.values()]) / len(su)
        rw = np.mean(list(grp.replicates(20000, g).values()), axis=0).var()
        nv = np.mean(list(grp.replicates(20000, g, "naive").values()), axis=0).var()
        self.assertAlmostEqual(rw / theo, 1.0, delta=0.06)
        self.assertAlmostEqual(nv / theo, 0.75, delta=0.06)

    def test_prob_superiority_and_iqm(self):
        self.assertEqual(A.prob_superiority([1, 1], [0, 0]), 1.0)
        self.assertEqual(A.prob_superiority([0, 1], [0, 1]), 0.5)
        self.assertEqual(A.iqm([0, 1, 2, 3, 100, -100, 1, 2]), 1.5)

    def test_reestimate_n(self):
        self.assertEqual(A.reestimate_n(2.0, 0.0, CFG)["n"], 1200)
        big = A.reestimate_n(6.0, 0.3, CFG)
        self.assertEqual(big["n"], 2400)
        self.assertTrue(big["capped"])
        mid = A.reestimate_n(4.0, 0.0, CFG)
        self.assertEqual(mid["n"] % 120, 0)
        self.assertGreater(mid["n"], 1200)

    def test_no_hidden_decision_constants(self):
        """analysis.py no contiene literales de umbral (salvo 0, 1, 2 y las proporciones de IQM / empates)."""
        with open(os.path.join(os.path.dirname(HERE), "analysis.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        nums = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, (int, float))
                and not isinstance(n.value, bool)}
        # 50: recorte del listado de pares rotos en el informe (no es un umbral)
        self.assertLessEqual(nums, {0, 1, 2, 0.0, 1.0, 0.25, 0.5, 50})


class TestE3(unittest.TestCase):
    def cfg(self):
        c = copy.deepcopy(CFG)
        c["E3_cribado"]["b_star"] = "b_direct_U"
        return c

    def test_screen_refuses_without_b_star(self):
        with self.assertRaises(ValueError):
            A.analyze_E3_screen([], CFG, B=B)

    def test_screen_selection_and_S2(self):
        g = rng(7)
        rows = []
        for D in CFG["E3_cribado"]["delays"]:
            for riv in CFG["E3_cribado"]["rivals"]:
                for arm, mu in (("a_own", 0.0), ("b_direct_U", 1.5 if D == 6 else 0.0), ("b_oracle_L", 1.5)):
                    rows += synth.valid_rows("E3_cribado", arm, D, riv, 48, g, mu=mu, run_id=f"{arm}{D}{riv}")
        res = A.run_stage(rows, "E3_cribado", self.cfg(), B=B)
        self.assertEqual(res["confirmed_D"], [12, 6])
        self.assertFalse(res["S2"]["stop"])
        for r in rows:
            if r["arm"] == "b_oracle_L":                      # pierde siempre: Δ < 0 en toda D
                synth.set_wins([r], 0)
        res = A.run_stage(rows, "E3_cribado", self.cfg(), B=B)
        self.assertTrue(res["S2"]["stop"])
        self.assertEqual(res["confirmed_D"], [])

    def confirm_rows(self, mu_b, seed=9, n_block=240, sigma=2.0, c_mu=0.0):
        g = rng(seed)
        rows = []
        for arm, mu in (("a_own", 0.0), ("a", 0.0), ("b_direct_U", mu_b), ("c", c_mu)):
            for blk in range(5):
                for riv in CFG["E3_confirmacion"]["rivals"]:
                    rows += synth.valid_rows("E3_confirmacion", arm, 12, riv, n_block // 2, g, mu=mu, sigma=sigma,
                                             run_id=f"{arm}{blk}{riv}", cell_id=f"{arm}|{blk}|{riv}",
                                             block=blk, ckpt_id=f"{arm}-{blk}")
        return rows

    def test_confirmation_verdicts(self):
        res = A.run_stage(self.confirm_rows(1.5), "E3_confirmacion", self.cfg(), B=B, confirmed_D=[12])
        v = {h["name"]: h for h in res["hypotheses"]}
        self.assertEqual(v["HP-1a"]["verdict"], "mejora")
        self.assertEqual(v["HP-1"]["verdict"], "mejora")
        self.assertIn("hp2_kills_line", v["HP-2"])
        self.assertFalse(v["HP-2"]["hp2_kills_line"])
        res0 = A.run_stage(self.confirm_rows(0.0, sigma=1.0), "E3_confirmacion", self.cfg(), B=B, confirmed_D=[12])
        v0 = {h["name"]: h for h in res0["hypotheses"]}
        self.assertEqual(v0["HP-1a"]["verdict"], "sin_efecto")
        self.assertEqual(v0["HP-2"]["margin"]["n_units"], (5, 5))

    def test_est_r_requires_ckpt_id(self):
        rows = self.confirm_rows(0.0)
        for r in rows:
            r.pop("ckpt_id")
        with self.assertRaises(S.SchemaError):
            A.run_stage(rows, "E3_confirmacion", self.cfg(), B=B, confirmed_D=[12])


if __name__ == "__main__":
    unittest.main()
