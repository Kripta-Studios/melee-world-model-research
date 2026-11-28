"""Pruebas del adaptador caché <-> Game de Faynt (T-12). Sintéticas salvo la última, que usa una partida de train
si la caché local existe (se salta si no). Ejecutar desde la raíz:

  python -X utf8 -m unittest pilot.e1.tests.test_adapter_faynt -v
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import sys
import types
import unittest
from collections import namedtuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E1 = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(E1, "..", ".."))
sys.path.insert(0, E1)

import adapter_faynt as AD  # noqa: E402
import e1common as E  # noqa: E402

import export_cache as XC  # noqa: E402  (pilot/e0/models)

SLIPPI_TYPES = os.path.join(REPO, "sources", "vladfi1__slippi-ai", "slippi_ai", "types.py")
HAS_LIBMELEE = importlib.util.find_spec("melee") is not None
T12_REPLAY_SHA1 = "fff56e6acd4d3df15511a4676534e5e264d55c00"
T12_REPLAY_SHA256 = "905070e316ca9017af1a0ded725b9ee6167b9a741f8cd97049dce51dc4289b7e"


class TestThirdPartyNotice(unittest.TestCase):
    def test_item_assigner_carries_exact_upstream_mit_notice_and_revision(self):
        with open(os.path.join(E1, "adapter_faynt.py"), encoding="utf-8") as fh:
            source = fh.read()
        exact_mit = """MIT License

Copyright (c) 2020 Vlad Firoiu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""
        self.assertIn(exact_mit, source)
        self.assertIn("5ada33e90c6c87fe83a1fb2d1a8105a96fd7b05b", source)
        self.assertIn("slippi_db/parsing_utils.py lines 60-86", source)
        self.assertIn("a632127717250e9d7d32a7451f8fecb668da1003e333850a4808bcce38348112", source)
        self.assertIn("ItemAssigner.clone is a local addition outside that scope", source)


def synth_npz(n=40, seed=0):
    """NPZ A6 sintético con los campos que usan convert / el adaptador (2 puertos)."""
    rng = np.random.default_rng(seed)
    z = {"frame_id": np.arange(-3, n - 3, dtype=np.int32)}
    for c in E.CONT:
        z[c] = rng.normal(0, 30, (n, 2)).astype("f4")
    z["percent"] = np.abs(z["percent"]) * 3
    z["shield"] = rng.uniform(0, 60, (n, 2)).astype("f4")
    z["action"] = rng.integers(0, 400, (n, 2)).astype("u2")
    z["facing"] = rng.choice([-1.0, 1.0], (n, 2)).astype("f4")
    for k, hi in (("airborne", 2), ("jumps_left", 3), ("stocks", 5), ("hurtbox", 3)):
        z[k] = rng.integers(0, hi, (n, 2)).astype("u1")
    z["flags4"] = rng.integers(0, 256, (n, 2)).astype("u1")
    bits = [0x0100, 0x0200, 0x0400, 0x0800, 0x0010, 0x0040, 0x0020, 0x0008]
    bp = np.zeros((n, 2), np.int64)
    for m in bits:
        bp |= np.where(rng.random((n, 2)) < 0.2, m, 0)
    z["buttons_phys"] = bp.astype("u2")
    for k in ("joy_x", "joy_y", "cstick_x", "cstick_y"):
        z[k] = (rng.integers(-80, 81, (n, 2)) / 80).astype("f4")
    for k in ("trig_l_phys", "trig_r_phys"):
        z[k] = (rng.integers(0, 141, (n, 2)) / 140).astype("f4")
    # campos procesados con las reglas comprobadas sobre datos reales (ADAPTER.md §3)
    bb = np.stack([(bp & m) != 0 for m in bits], -1)
    pb = AD.processed_buttons(bb)
    z["buttons"] = sum(np.where(pb[..., j], m, 0) for j, m in enumerate(bits)).astype("u4")
    z["trigger"] = AD.processed_trigger(np.round(z["trig_l_phys"] * 140), np.round(z["trig_r_phys"] * 140), bb)
    z["character"] = np.full((n, 2), 1, "u1")
    z["meta_json"] = np.array(json.dumps({"ports": [0, 1]}))
    return z


class TestMirrors(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(SLIPPI_TYPES), "sin el clon de slippi-ai")
    def test_field_order_matches_slippi_ai_types(self):
        with open(SLIPPI_TYPES, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        want = {}
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                want[node.name] = [s.target.id for s in node.body if isinstance(s, ast.AnnAssign)]
        for cls in AD.MIRROR_CLASSES:
            self.assertEqual(list(cls._fields), want[cls.__name__], cls.__name__)

    def test_to_slippi_builds_real_classes_by_name(self):
        T = types.SimpleNamespace(**{c.__name__: namedtuple(c.__name__, c._fields) for c in AD.MIRROR_CLASSES})
        row = np.zeros((2, E.NC), np.float32)
        g = AD.game_from_row(row, characters=(1, 1), stage_external=31, frame_id=0)
        real = AD.to_slippi(g, T)
        self.assertIs(type(real), T.Game)
        self.assertIs(type(real.p0.controller.buttons), T.Buttons)
        self.assertIs(type(real.items.item_14), T.Item)
        self.assertEqual(AD.leaf_values(real), AD.leaf_values(g))
        self.assertEqual(list(AD.flatten(g).values()), AD.leaf_values(g))


class TestControls(unittest.TestCase):
    def test_scalar_controller_equals_vector_rules(self):
        rng = np.random.default_rng(1)
        for _ in range(500):
            c = np.zeros(14)
            c[:8] = rng.random(8) < 0.3
            c[8:12] = rng.integers(-80, 81, 4)
            c[12:14] = rng.integers(0, 141, 2)
            ctl = AD.controller_from_ctrl14(c)
            self.assertEqual(list(ctl.buttons), list(AD.processed_buttons(c[:8] > 0.5)))
            self.assertAlmostEqual(float(ctl.shoulder), float(AD.processed_trigger(c[12], c[13], c[:8] > 0.5)), 7)
            self.assertAlmostEqual(float(ctl.main_stick.x), float(AD.stick_libmelee(c[8])), 6)
            self.assertAlmostEqual(float(ctl.c_stick.y), float(AD.stick_libmelee(c[11])), 6)

    def test_processed_rules(self):
        z = np.zeros(8, bool)
        zz = z.copy(); zz[4] = True                      # Z
        ll = z.copy(); ll[5] = True                      # L digital
        self.assertTrue(AD.processed_buttons(zz)[0])     # Z -> A procesado
        self.assertAlmostEqual(float(AD.processed_trigger(140, 0, zz)), 49 / 140, 6)
        self.assertAlmostEqual(float(AD.processed_trigger(0, 0, ll)), 1.0, 6)
        self.assertEqual(float(AD.processed_trigger(42, 10, z)), 0.0)
        self.assertAlmostEqual(float(AD.processed_trigger(43, 10, z)), 43 / 140, 6)
        both = zz.copy(); both[5] = True                 # Z gana a L digital
        self.assertAlmostEqual(float(AD.processed_trigger(140, 140, both)), 49 / 140, 6)

    def test_packed_inverse_on_sticks(self):
        c = AD.ctrl14_from_faynt_packed([0.5 + 40 / 160, 0.5 - 80 / 160, 0.5, 0.5, 0.0] + [1, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(c[8:12].tolist(), [40, -80, 0, 0])
        self.assertEqual(c[:8].tolist(), [1, 0, 0, 0, 0, 0, 0, 0])


class TestRows(unittest.TestCase):
    def test_a6_frame_to_row_equals_export_cache(self):
        z = synth_npz()
        keep = z["frame_id"] >= 0
        ref = E.raw_rows(XC.convert(z))
        got = AD.a6_frame_to_row({k: v[keep] for k, v in z.items() if k != "meta_json"})
        np.testing.assert_array_equal(got, ref)
        i = 5
        one = AD.a6_frame_to_row({k: v[keep][i] for k, v in z.items() if k not in ("meta_json", "frame_id")})
        np.testing.assert_array_equal(one, ref[i])

    def test_roundtrip_matches_direct_path(self):
        z = synth_npz(seed=3)
        keep = z["frame_id"] >= 0
        R = E.raw_rows(XC.convert(z))
        for persp in ((0, 1), (1, 0)):
            for i in range(len(R)):
                fr = {k: v[keep][i] for k, v in z.items() if k != "meta_json"}
                gd = AD.a6_frame_to_game(fr, stage_external=32, perspective=persp)
                gc = AD.game_from_row(R[i][list(persp)], characters=(1, 1), stage_external=32, frame_id=i)
                a, b = np.array(AD.leaf_values(gc), float), np.array(AD.leaf_values(gd), float)
                np.testing.assert_allclose(a, b, atol=1e-6)

    def test_predicted_values_are_clipped(self):
        r = np.zeros(E.NC)
        ci = {c: i for i, c in enumerate(E.CONT)}
        r[ci["percent"]], r[ci["shield"]], r[E.I_JMP], r[E.I_ACT] = -3.2, np.nan, -1, 7.6
        p = AD.player_from_row(r, 1)
        self.assertEqual((int(p.percent), float(p.shield_strength), int(p.jumps_left), int(p.action)), (0, 0.0, 0, 8))
        r[ci["percent"]] = 1500.0
        self.assertEqual(int(AD.player_from_row(r, 1).percent), 999)
        with self.assertRaises(NotImplementedError):
            AD.player_from_row(r, 0x0E)

    def test_randall_only_on_yoshis(self):
        self.assertEqual(tuple(AD.randall_of(31, 10)), (0.0, 0.0))
        self.assertTrue(np.isnan(AD.randall_of(8, 10).x))
        r = AD.randall_of(8, 10, randall_fn=lambda f: (f, -2.0, 4.0))
        self.assertEqual((float(r.x), float(r.y)), (1.0, 10.0))

    def test_gamestate_duck_typing(self):
        NS = types.SimpleNamespace
        B = namedtuple("Btn", "name")
        cs = NS(button={B("BUTTON_A"): True, B("BUTTON_Z"): False}, main_stick=(0.75, 0.5), c_stick=(0.5, 0.0),
                l_shoulder=0.5, r_shoulder=0.0)
        pl = NS(position=NS(x=1.0, y=2.0), speed_air_x_self=0.1, speed_y_self=0.2, speed_x_attack=0.0,
                speed_y_attack=0.0, speed_ground_x_self=0.3, percent=12, shield_strength=60.0, action_frame=3.0,
                hitlag_left=0.0, hitstun_frames_left=0.0, action=NS(value=14), facing=False, on_ground=True,
                jumps_left=2, stock=4, invulnerable=True, controller_state=cs)
        gs = NS(players={1: pl, 2: pl})
        R = AD.gamestate_to_row(gs, (1, 2))
        self.assertEqual(R.shape, (2, E.NC))
        self.assertEqual(R[0, E.I_FAC], -1)
        self.assertEqual(R[0, E.I_HRT], 1)
        self.assertEqual(R[0, E.CTRL0 + 0], 1)
        self.assertEqual(R[0, E.CTRL0 + 8], 40)
        self.assertEqual(R[0, E.CTRL0 + 11], -80)
        self.assertEqual(R[0, E.CTRL0 + 12], 70)


class TestItems(unittest.TestCase):
    def test_assigner_stable_slots_and_reuse(self):
        a = AD.ItemAssigner()
        self.assertEqual(a.assign([10, 11]), [0, 1])
        self.assertEqual(a.assign([11, 12]), [1, 0])      # 10 libera la ranura 0, que reutiliza 12
        self.assertEqual(a.assign([12, 11, 13]), [0, 1, 2])
        b = a.clone()
        b.assign([99])
        self.assertEqual(a.assign([12, 11, 13]), [0, 1, 2])

    def test_I1_ballistic_and_expiry(self):
        prev = [AD.ItemObs(1, 0, 54, 0, 0.0, 0.0, 7.0, 0.0, 10.0), AD.ItemObs(2, 1, 74, 0, 5.0, 5.0, 0, 0, 1400.0)]
        cur = [AD.ItemObs(1, 0, 54, 0, 7.0, 0.0, 7.0, 0.0, 9.0), AD.ItemObs(2, 1, 74, 0, 5.0, 5.0, 0, 0, 1400.0),
               AD.ItemObs(3, 0, 54, 0, 1.0, 1.0, -3.0, 0.5, 20.0)]
        out = {it.spawn_id: it for it in AD.items_I1(prev, cur, 6)}
        self.assertEqual((out[1].x, out[1].y), (49.0, 0.0))
        self.assertEqual((out[2].x, out[2].y), (5.0, 5.0))
        self.assertEqual((out[3].x, out[3].y), (1.0 - 18.0, 4.0))    # nace en F: velocidad informada
        self.assertIn(1, {it.spawn_id for it in AD.items_I1(prev, cur, 8)})       # 9 - 8 = 1 -> vive
        self.assertNotIn(1, {it.spawn_id for it in AD.items_I1(prev, cur, 9)})    # 9 - 9 = 0 -> caduca
        self.assertIn(1, {it.spawn_id for it in AD.items_I1(prev, cur, 9, expire=False)})
        self.assertIn(3, {it.spawn_id for it in AD.items_I1(prev, cur, 40)})      # sin dos lecturas, no caduca
        self.assertEqual(AD.items_I0(cur, 6), cur)

    def test_expiry_boundary(self):
        prev = [AD.ItemObs(1, 0, 54, 0, 0.0, 0.0, 1, 0, 10.0)]
        cur = [AD.ItemObs(1, 0, 54, 0, 1.0, 0.0, 1, 0, 9.0)]
        self.assertEqual(len(AD.items_I1(prev, cur, 8)), 1)   # timer 1 en F+8: último frame visible
        self.assertEqual(len(AD.items_I1(prev, cur, 9)), 0)

    def test_present_items_does_not_touch_main_assigner(self):
        a = AD.ItemAssigner()
        cur = [AD.ItemObs(5, 0, 54, 0, 0.0, 0.0, 1, 0, 30.0)]
        AD.items_to_faynt(cur, a)
        before = (dict(a.item_assignments), list(a.free_slots))
        its = AD.present_items("I1", [], cur, 6, a)
        self.assertEqual(before, (a.item_assignments, a.free_slots))
        self.assertTrue(its.item_0.exists)
        self.assertEqual(float(its.item_0.x), 6.0)

    def test_cache_tracker_keeps_identity(self):
        tr = AD.CacheItemTracker()
        f0 = np.zeros((4, 7)); f0[0] = [1, 0, 54, 0.0, 0.0, 7.0, 0.0]
        f1 = np.zeros((4, 7)); f1[0] = [1, 0, 54, 7.0, 0.0, 7.0, 0.0]; f1[1] = [1, 1, 54, 50, 0, -7, 0]
        a, b = tr.step(f0), tr.step(f1)
        self.assertEqual(a[0].spawn_id, b[0].spawn_id)
        self.assertNotEqual(b[1].spawn_id, b[0].spawn_id)
        self.assertEqual(b[0].state, 0)
        flip = AD.CacheItemTracker(flip_owner=True).step(f1)
        self.assertEqual([it.owner for it in flip], [1, 0])


class TestPresent(unittest.TestCase):
    def test_present_game_replaces_and_counts_other(self):
        row = np.zeros((2, E.NC), np.float32)
        row[:, E.I_ACT] = 14
        sF = AD.game_from_row(row, characters=(1, 2), stage_external=31, frame_id=100)
        pred = row.copy()
        ci = {c: i for i, c in enumerate(E.CONT)}
        pred[:, ci["pos_x"]] = [10.0, -10.0]
        pred[:, E.I_ACT] = [20, 30]
        own = np.zeros(14); own[0] = 1
        opp = np.zeros(14); opp[8] = 80
        st = AD.PresentStats()
        g = AD.present_game(sF, pred, own_ctrl14=own, opp_ctrl14=opp, items=AD.EMPTY_ITEMS, frame_id_present=106,
                            stage_external=31, action_is_other=(False, True), stats=st)
        self.assertEqual((float(g.p0.x), float(g.p1.x)), (10.0, -10.0))
        self.assertEqual((int(g.p0.action), int(g.p1.action)), (20, 14))     # OTHER -> acción de s_F
        self.assertEqual((st.n, st.other_fallback), (2, 1))
        self.assertTrue(g.p0.controller.buttons.A)
        self.assertEqual(float(g.p1.controller.main_stick.x), 1.0)
        self.assertEqual((int(g.p0.character), int(g.p1.character)), (1, 2))
        self.assertEqual(g.stage, sF.stage)

    def test_other_mask_from_vocab(self):
        ids, other = AD.other_mask_from_vocab([0, 2, 1], [14, 20])
        self.assertEqual(ids.tolist(), [14, -1, 20])
        self.assertEqual(other.tolist(), [False, True, False])


@unittest.skipUnless(HAS_LIBMELEE, "libmelee no instalado")
class TestRealLibmelee(unittest.TestCase):
    def test_projectile_expiration_frames_becomes_item_timer(self):
        """Detecta usar el antiguo/supuesto `frame` en vez del atributo real de libmelee 0.47.6."""
        import melee

        projectile = melee.Projectile(owner=1, expiration_frames=37, spawn_id=np.uint32(123))
        gs = melee.GameState(projectiles=[projectile])

        [item] = AD.gamestate_items(gs, ports=(1, 2))

        self.assertEqual(item.timer, 37.0)

    @unittest.skipUnless(os.environ.get("T12_SLP"), "define T12_SLP para la paridad sobre replay")
    def test_replay_matches_slippi_ai_parser(self):
        """Paridad reproducible del camino GameState -> fila -> Game contra el parser que consume Faynt."""
        import melee
        from slippi_db.parse_libmelee import Parser

        with open(os.environ["T12_SLP"], "rb") as replay:
            self.assertEqual(hashlib.file_digest(replay, "sha1").hexdigest(), T12_REPLAY_SHA1)
        with open(os.environ["T12_SLP"], "rb") as replay:
            self.assertEqual(hashlib.file_digest(replay, "sha256").hexdigest(), T12_REPLAY_SHA256)
        stage_external = {name: external for external, name in AD.STAGE_NAME_BY_EXTERNAL.items()}
        console = melee.Console(is_dolphin=False, allow_old_version=True, path=os.environ["T12_SLP"])
        self.assertTrue(console.connect())
        parser = Parser()
        assigner = AD.ItemAssigner()
        checked = 0
        limit = int(os.environ.get("T12_MAX_FRAMES", "3000"))
        while checked < limit and (gs := console.step()) is not None:
            if len(gs.players) != 2 or gs.stage.name not in stage_external:
                continue
            ports = sorted(gs.players)
            direct = parser.get_game(gs)
            row = AD.gamestate_to_row(gs, ports)
            observed = AD.gamestate_items(gs, ports)
            self.assertEqual(len(observed), len(gs.projectiles))
            for item, projectile in zip(observed, gs.projectiles):
                self.assertEqual(item.timer, float(projectile.expiration_frames))
            items, _ = AD.items_to_faynt(observed, assigner)
            fod = ((gs.fod_platforms.left, gs.fod_platforms.right)
                   if gs.fod_platforms else (0.0, 0.0))
            converted = AD.game_from_row(
                row,
                characters=[gs.players[port].character.value for port in ports],
                stage_external=stage_external[gs.stage.name],
                frame_id=gs.frame,
                items=items,
                randall_fn=melee.randall_position,
                fod=fod,
                stage_value_fn=lambda name: melee.Stage[name].value,
            )
            self.assertEqual(AD.flatten(converted), AD.flatten(direct))
            checked += 1
        self.assertEqual(checked, limit)


CACHE = os.path.join(E.CACHE_ROOT, "e1_v1_trval_items")


@unittest.skipUnless(os.path.exists(os.path.join(CACHE, "index.json")), "sin caché local")
class TestRealTrainGame(unittest.TestCase):
    def test_first_train_game_rows_and_controls(self):
        import adapter_parity as P
        import common as C
        g = P.select_games(CACHE, 1, 0, seed=123)[0]
        self.assertEqual(E.expected_split(g["sha1"]), "train")
        with np.load(os.path.join(g["source_dir"], g["sha1"] + ".npz")) as zf:
            z = {k: zf[k] for k in zf.files}
        keep = z["frame_id"] >= 0
        n = 600
        arrs = {f: np.load(os.path.join(CACHE, f + ".npy"), mmap_mode="r") for f in C.ALL_FIELDS}
        R_cache = E.raw_rows({f: np.asarray(arrs[f][g["start"]:g["start"] + n]) for f in C.ALL_FIELDS})
        R = AD.a6_frame_to_row({k: z[k][keep][:n] for k in P.A6_KEYS})
        np.testing.assert_array_equal(R, R_cache)
        for i in range(0, n, 7):
            fr = {k: z[k][keep][i] for k in P.A6_KEYS}
            fr["frame_id"] = z["frame_id"][keep][i]
            gd = AD.a6_frame_to_game(fr, stage_external=g["stage"])
            gc = AD.game_from_row(R_cache[i], characters=tuple(int(c) for c in z["character"][keep][i]),
                                  stage_external=g["stage"], frame_id=i)
            np.testing.assert_allclose(np.array(AD.leaf_values(gc.p0), float), np.array(AD.leaf_values(gd.p0), float),
                                       atol=1e-6)


if __name__ == "__main__":
    unittest.main()
