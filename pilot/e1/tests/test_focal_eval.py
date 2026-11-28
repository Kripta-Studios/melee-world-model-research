"""Pruebas CPU del evaluador focal (T-11): plan sellado, rechazo por hash, guarda anti-test, determinismo,
reanudación tras corte (resultado idéntico byte a byte) e independencia del orden de proceso.

Todo con una caché y checkpoints sintéticos en un directorio temporal; no se leen datos reales salvo en la prueba
V_a/V_b, que solo abre ``index.json`` de la caché train/val si existe.

python -X utf8 -m unittest pilot/e1/tests/test_focal_eval.py -v
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
E1 = os.path.dirname(HERE)
sys.path.insert(0, E1)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import e1common as E  # noqa: E402
import data as DT  # noqa: E402
import train as TR  # noqa: E402
import focal_common as FC  # noqa: E402
import focal_plan as FP  # noqa: E402
import focal_eval as FE  # noqa: E402
import focal_aggregate as FA  # noqa: E402
from test_e1 import synth_vocab  # noqa: E402

C = DT.C
TINY = ["--device", "cpu", "--d", "32", "--D", "16", "--enc-depth", "1", "--hid", "32", "--sigreg-proj", "8"]


def shas_with_split(split: str, count: int, start: int = 0) -> list[str]:
    out, i = [], start
    while len(out) < count:
        s = hashlib.sha1(f"focal-{i}".encode()).hexdigest()
        if E.expected_split(s) == split:
            out.append(s)
        i += 1
    return out


def synth_game_fields(n: int, rng: np.random.Generator, noise: float = 0.1) -> dict:
    """Campos con estructura: acciones en tramos de 5 frames (la tabla tiene contextos comprometidos) y ruido."""
    t = np.arange(n)
    v = {}
    for c in C.CONT:
        v[c] = rng.normal(size=(n, 2)).astype(np.float32)
    act = np.stack([14 + (t // 5) % 6, 20 + (t // 7) % 5], 1)
    flip = rng.random((n, 2)) < noise
    act[flip] = rng.integers(0, 40, flip.sum())
    v["action"] = act.astype(np.uint16)
    v["action_frame"] = np.stack([t % 5, t % 7], 1).astype(np.float32)
    v["hitlag_left"] = np.zeros((n, 2), np.float32)
    v["hitstun_left"] = (rng.random((n, 2)) < 0.05).astype(np.float32) * 3
    v["facing"] = np.where(rng.random((n, 2)) < 0.5, -1, 1).astype(np.int8)
    v["airborne"] = (rng.random((n, 2)) < 0.2).astype(np.uint8)
    v["jumps_left"] = np.full((n, 2), 2, np.uint8)
    v["stocks"] = np.full((n, 2), 4, np.uint8)
    v["hurtbox"] = np.zeros((n, 2), np.uint8)
    v["hitstun_flag"] = (v["hitstun_left"] > 0).astype(np.uint8)
    v["buttons_phys"] = (rng.integers(0, 2, (n, 2)) * 0x0100 + rng.integers(0, 2, (n, 2)) * 0x0200).astype(np.uint16)
    for c in ("joy_x", "joy_y", "cstick_x", "cstick_y"):
        v[c] = (rng.integers(-8, 9, (n, 2)) * 10).astype(np.int8)
    v["joy_y"][:] = 0
    v["cstick_x"][:] = 0
    v["cstick_y"][:] = 0
    v["trig_l"] = np.zeros((n, 2), np.uint8)
    v["trig_r"] = np.zeros((n, 2), np.uint8)
    for k, dt in C.DTYPES.items():
        v[k] = v[k].astype(np.dtype(dt))
    return v


def make_cache(root: str, n_val: int = 3, n_train: int = 4, n: int = 140, seed: int = 0,
               extra_games: list | None = None, noise: float = 0.1) -> str:
    rng = np.random.default_rng(seed)
    cache = os.path.join(root, "cache")
    os.makedirs(cache, exist_ok=True)
    plan = [(s, "val") for s in shas_with_split("val", n_val)] + [(s, "train") for s in shas_with_split("train", n_train)]
    plan += list(extra_games or [])
    cols = {k: [] for k in C.ALL_FIELDS}
    games, start = [], 0
    for i, (sha, split) in enumerate(plan):
        ni = n + 7 * i
        v = synth_game_fields(ni, rng, noise)
        for k in C.ALL_FIELDS:
            cols[k].append(v[k])
        games.append(dict(sha1=sha, split=split, stage=2, n=ni, start=start))
        start += ni
    for k in C.ALL_FIELDS:
        np.save(os.path.join(cache, k + ".npy"), np.concatenate(cols[k]))
    idx = dict(games=games, n_rows=start, split_key=E.SPLIT_KEY, split_name=E.SPLIT_NAME,
               splits=sorted({s for _, s in plan}), contains_test=any(s == "test" for _, s in plan))
    with open(os.path.join(cache, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(idx, fh)
    with open(os.path.join(cache, "vocab.json"), "w", encoding="utf-8") as fh:
        json.dump(synth_vocab(), fh)
    return cache


def make_checkpoint(root: str, arm: str, cache: str, seed: int = 0) -> str:
    with open(os.path.join(cache, "index.json"), encoding="utf-8") as fh:
        idx = json.load(fh)
    V = DT.Vocab(synth_vocab())
    args = TR.parse_args(["--arm", arm] + TINY)
    torch.manual_seed(seed)
    stats = (torch.zeros(12), torch.ones(12), torch.ones(12), torch.ones(len(args.offsets), 12))
    model = TR.build_model(args, V, *stats)
    cfg = vars(args) | dict(train_games=[g["sha1"] for g in idx["games"] if g["split"] == "train"],
                            val_games=[g["sha1"] for g in idx["games"] if g["split"] == "val"],
                            total_steps=2000, batch=1024, precision="fp32", attn="math", tf32=False)
    run = os.path.join(root, f"run_{arm}")
    os.makedirs(run, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg}, os.path.join(run, "ckpt.pt"))
    with open(os.path.join(run, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    return run


def synth_spec(cache: str, ck: dict, reps: int = 200) -> dict:
    return dict(
        name="synthetic", cache=cache, games="val",
        anchor_sets=dict(a16=dict(m=16, block=8, h_max=19), a24=dict(m=24, block=8, h_max=19)),
        checkpoints=ck,
        evaluations=[
            dict(id="q", metric="q_ctrl", roles=dict(model="q"), anchor_set="a16",
                 params=dict(horizons=[1, 7, 13, 19])),
            dict(id="q_ihuman", metric="q_ctrl", roles=dict(model="q"), anchor_set="a16",
                 params=dict(horizons=[7, 13], regime="I_human")),
            dict(id="w0", metric="w0s_ar", roles=dict(model="w0"), anchor_set="a16",
                 params=dict(horizons=[4, 8], variant="oracle_u")),
            dict(id="pq", metric="w0s_present_q", roles=dict(model="w0", q="q"), anchor_set="a16", batch=4,
                 params=dict(horizons=[4], K=2, rng_mode="per_unit")),
            dict(id="w1", metric="w1l", roles=dict(model="w1"), anchor_set="a16", params=dict(horizons=[4, 8])),
            dict(id="dir", metric="w0s_direct", roles=dict(model="dir"), anchor_set="a16",
                 params=dict(horizons=[4, 8, 18, 19])),
            dict(id="table", metric="table_rc", roles={}, anchor_set="a24", params=dict(horizons=[7, 13, 19])),
        ],
        runtime=dict(device="cpu", threads=1, sdpa="math", batch=8),
        aggregate=dict(bootstrap_reps=reps, comparisons=[
            dict(id="w0_vs_dir", a="w0", b="dir", quantity="action_error", subset="all", horizons=[4, 8])]))


_FROZEN_CODE = None
_REAL_FINGERPRINT = FC.code_fingerprint


def freeze_code_fingerprint():
    """Otro agente edita models.py/train.py/evaluate.py mientras corren las pruebas. El plan sellado se niega,
    con razón, a correr si cambian; en las pruebas se congela la huella al empezar (solo en este proceso y en los
    subprocesos que lanzan las pruebas, nunca en el código de producción)."""
    global _FROZEN_CODE
    if _FROZEN_CODE is None:
        _FROZEN_CODE = _REAL_FINGERPRINT()
    FC.code_fingerprint = lambda here=None: _FROZEN_CODE
    return _FROZEN_CODE


SUBPROCESS_EVAL = (
    "import json,sys; sys.path.insert(0, sys.argv[1]); import focal_common as FC; "
    "fp=json.load(open(sys.argv[2], encoding='utf-8')); FC.code_fingerprint=lambda here=None: fp; "
    "import focal_eval as FE; sys.exit(FE.main(sys.argv[3:]))")


class FocalFixture(unittest.TestCase):
    """Caché y checkpoints sintéticos compartidos por la clase (se crean una vez)."""

    @classmethod
    def setUpClass(cls):
        freeze_code_fingerprint()
        cls.tmp = tempfile.mkdtemp(prefix="focal_test_")
        cls.cache = make_cache(cls.tmp)
        cls.ck = {name: make_checkpoint(cls.tmp, arm, cls.cache, seed=i)
                  for i, (name, arm) in enumerate((("q", "q"), ("w0", "w0s"), ("w1", "w1l"), ("dir", "w0s_direct")))}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def new_plan(self, name: str, spec: dict | None = None) -> tuple[str, str]:
        root = os.path.join(self.tmp, name)
        plan, anchors = FP.build_plan(spec or synth_spec(self.cache, self.ck))
        return root, FP.write_plan(root, plan, anchors)

    @staticmethod
    def agg_bytes(root: str) -> dict:
        d = os.path.join(root, "aggregate")
        out = {}
        for name in sorted(os.listdir(d)):
            with open(os.path.join(d, name), "rb") as fh:
                out[name] = fh.read()
        return out

    @staticmethod
    def unit_bytes(root: str) -> dict:
        out = {}
        base = os.path.join(root, "units")
        for dirpath, _, files in os.walk(base):
            for name in files:
                if name.endswith(".npz"):
                    with open(os.path.join(dirpath, name), "rb") as fh:
                        out[os.path.relpath(os.path.join(dirpath, name), base)] = fh.read()
        return out


class TestPlanAndGuards(FocalFixture):
    def test_plan_is_deterministic_and_immutable(self):
        p1, a1 = FP.build_plan(synth_spec(self.cache, self.ck))
        p2, a2 = FP.build_plan(synth_spec(self.cache, self.ck))
        self.assertEqual(FC.canonical_json(p1), FC.canonical_json(p2))
        self.assertEqual(FC.npz_bytes(a1), FC.npz_bytes(a2))
        root = os.path.join(self.tmp, "immutable")
        FP.write_plan(root, p1, a1)
        FP.write_plan(root, p2, a2)                       # mismo contenido: se admite
        p3 = dict(p1, name="otro")
        with self.assertRaises(FC.PlanMismatch):
            FP.write_plan(root, p3, a1)
        # semillas por unidad: deterministas, distintas entre unidades y fijadas en el plan
        seeds = [u["seed"] for u in p1["units"]]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertEqual(p1["units"], FP.enumerate_units(p1))

    def test_refuses_wrong_plan_hash_and_tampering(self):
        root, sha = self.new_plan("tamper")
        with self.assertRaises(FC.PlanMismatch):
            FE.read_plan(root, "0" * 64)
        with self.assertRaises(FC.PlanMismatch):
            FE.read_plan(root, "")
        FE.read_plan(root, sha)
        path = os.path.join(root, "anchors.npz")
        with open(path, "rb") as fh:
            good = fh.read()
        with open(path, "wb") as fh:
            fh.write(good[:-1] + bytes([good[-1] ^ 1]))
        with self.assertRaises(FC.PlanMismatch):
            FE.read_plan(root, sha)
        with open(path, "wb") as fh:
            fh.write(good)
        plan_path = os.path.join(root, "plan.json")
        with open(plan_path, "rb") as fh:
            raw = fh.read()
        with open(plan_path, "wb") as fh:
            fh.write(raw.replace(b'"name": "synthetic"', b'"name": "synthetiC"'))
        with self.assertRaises(FC.PlanMismatch):
            FE.read_plan(root, sha)

    def test_refuses_changed_code(self):
        root, sha = self.new_plan("codechange")
        frozen = FC.code_fingerprint()
        changed = dict(frozen, deps_sha256="0" * 64, files=dict(frozen["files"], **{"models.py": "0" * 64}))
        FC.code_fingerprint = lambda here=None: changed
        try:
            with self.assertRaises(FC.PlanMismatch):
                FE.run(root, sha)
        finally:
            freeze_code_fingerprint()
        FE.read_plan(root, sha)

    def test_aggregate_checks_only_code_it_runs(self):
        spec = synth_spec(self.cache, self.ck)
        spec["evaluations"] = [e for e in spec["evaluations"] if e["id"] == "q"]
        root, sha = self.new_plan("aggscope", spec)
        self.assertEqual(FE.run(root, sha), FE.EXIT_OK)
        frozen = FC.code_fingerprint()

        def drift(name):
            fp = dict(frozen, files=dict(frozen["files"], **{name: "0" * 64}))
            FC.code_fingerprint = lambda here=None: fp
        try:
            drift("evaluate.py")                 # la evaluación sí lo usa; la agregación no
            with self.assertRaises(FC.PlanMismatch):
                FE.read_plan(root, sha)
            man = FA.aggregate(root, sha)
            self.assertEqual(man["code_drift_not_used_by_aggregation"], ["evaluate.py"])
            for name in ("focal_metrics.py", "cal_checkpoint_eval.py", "predictability_reliability.py"):
                drift(name)
                with self.assertRaises(FC.PlanMismatch):
                    FA.aggregate(root, sha)
        finally:
            freeze_code_fingerprint()
        self.assertEqual(FA.aggregate(root, sha)["code_drift_not_used_by_aggregation"], [])

    def test_refuses_modified_checkpoint(self):
        tmp_ck = {k: v for k, v in self.ck.items()}
        alt = os.path.join(self.tmp, "ck_copy")
        shutil.copytree(self.ck["q"], alt)
        tmp_ck["q"] = alt
        spec = synth_spec(self.cache, tmp_ck)
        spec["evaluations"] = [e for e in spec["evaluations"] if e["id"] == "q"]
        root, sha = self.new_plan("ckmod", spec)
        with open(os.path.join(alt, "ckpt.pt"), "ab") as fh:
            fh.write(b"\0")
        with self.assertRaises(FC.PlanMismatch):
            FE.run(root, sha)
        self.assertFalse(any(self.unit_bytes(root)))

    def test_anti_test_guard(self):
        test_sha = shas_with_split("test", 1)[0]
        # 1) una partida de test en la lista del plan
        spec = synth_spec(self.cache, self.ck)
        spec["games"] = [test_sha]
        with self.assertRaises((E.TestSplitAccess, ValueError)):
            FP.build_plan(spec)
        # 2) una caché que contiene una partida de test (aunque el índice diga «val»)
        tmp = tempfile.mkdtemp(prefix="focal_testguard_")
        try:
            cache = make_cache(tmp, n_val=1, n_train=1, extra_games=[(test_sha, "val")])
            with self.assertRaises(E.TestSplitAccess):
                FP.build_plan(dict(synth_spec(cache, {}), evaluations=[], checkpoints={}))
            cache2 = make_cache(os.path.join(tmp, "b"), n_val=1, n_train=1, extra_games=[(test_sha, "test")])
            with self.assertRaises(E.TestSplitAccess):
                FP.build_plan(dict(synth_spec(cache2, {}), evaluations=[], checkpoints={}))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        # 3) rutas de la reserva independiente
        with self.assertRaises(E.TestSplitAccess):
            FC.guard_path("D:/melee-data/e1_independent_test/cache")
        with self.assertRaises(E.TestSplitAccess):
            FP.build_plan(dict(synth_spec(self.cache, self.ck), cache="D:/melee-data/e1_independent_test/x"))
        # 4) solo val: una partida de train en la evaluación se rechaza
        spec = synth_spec(self.cache, self.ck)
        with open(os.path.join(self.cache, "index.json"), encoding="utf-8") as fh:
            tr = [g["sha1"] for g in json.load(fh)["games"] if g["split"] == "train"]
        spec["games"] = tr[:1]
        with self.assertRaises(ValueError):
            FP.build_plan(spec)
        # 5) el assert de E0 sigue presente y la guarda de E1 no se ha tocado
        import common as C0
        with self.assertRaises(AssertionError):
            C0.assert_no_test([dict(sha1="x", split="test")])
        with self.assertRaises(E.TestSplitAccess):
            E.assert_split_allowed([dict(sha1=test_sha, split="test")])

    def test_checkpoint_trained_on_plan_game_is_rejected(self):
        run = os.path.join(self.tmp, "leaky")
        shutil.copytree(self.ck["q"], run, dirs_exist_ok=True)
        with open(os.path.join(run, "config.json"), encoding="utf-8") as fh:
            cfg = json.load(fh)
        cfg["train_games"] = cfg["train_games"] + cfg["val_games"][:1]
        with open(os.path.join(run, "config.json"), "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)
        spec = synth_spec(self.cache, dict(self.ck, q=run))
        spec["evaluations"] = [e for e in spec["evaluations"] if e["id"] == "q"]
        with self.assertRaises(ValueError):
            FP.build_plan(spec)

    def test_lookahead_beyond_plan_hmax_is_refused(self):
        spec = synth_spec(self.cache, self.ck)
        spec["anchor_sets"]["a16"]["h_max"] = 13
        with self.assertRaises(ValueError):          # q_ctrl pide h=19 > 13
            FP.build_plan(spec)


class TestRunResume(FocalFixture):
    def test_resume_after_stop_and_crash_is_byte_identical(self):
        ref_root, sha = self.new_plan("ref")
        self.assertEqual(FE.run(ref_root, sha), FE.EXIT_OK)
        FA.aggregate(ref_root, sha)
        ref, ref_units = self.agg_bytes(ref_root), self.unit_bytes(ref_root)
        self.assertIn("summary.json", ref)
        # determinismo: segunda pasada completa en otro directorio
        root2, sha2 = self.new_plan("ref2")
        self.assertEqual(sha2, sha)
        self.assertEqual(FE.run(root2, sha), FE.EXIT_OK)
        FA.aggregate(root2, sha)
        self.assertEqual(self.agg_bytes(root2), ref)
        self.assertEqual(self.unit_bytes(root2), ref_units)

        # corte limpio a mitad (plazo / max-units): código 3 y sin aggregate
        root3, _ = self.new_plan("stop")
        self.assertEqual(FE.run(root3, sha, max_units=5), FE.EXIT_PARTIAL)
        with self.assertRaises(FA.IncompleteRun):
            FA.aggregate(root3, sha)
        self.assertFalse(os.path.exists(os.path.join(root3, "aggregate")))
        n_done = len(self.unit_bytes(root3))
        # corte duro en un proceso aparte: muere tras escribir el npz y antes del json
        env = dict(os.environ, **{FE.CRASH_ENV: "3"})
        fp_path = os.path.join(self.tmp, "frozen_code.json")
        with open(fp_path, "w", encoding="utf-8") as fh:
            json.dump(_FROZEN_CODE, fh)
        proc = subprocess.run([sys.executable, "-X", "utf8", "-c", SUBPROCESS_EVAL, E1, fp_path, "--root", root3,
                               "--plan-sha256", sha], env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 9, proc.stderr[-2000:])
        self.assertEqual(len(self.unit_bytes(root3)), n_done + 3)   # el tercero tiene npz pero no json
        state = FE.inventory(root3, FE.read_plan(root3, sha), sha, clean=False)
        self.assertEqual(sum(state.values()), n_done + 2)
        # reanudación: no recalcula lo terminado y el resultado es idéntico byte a byte
        before = {k: v for k, v in self.unit_bytes(root3).items()}
        mtimes = {}
        for dirpath, _, files in os.walk(os.path.join(root3, "units")):
            for name in files:
                if name.endswith(".json"):
                    mtimes[os.path.join(dirpath, name)] = os.stat(os.path.join(dirpath, name)).st_mtime_ns
        self.assertEqual(FE.run(root3, sha), FE.EXIT_OK)
        for p, t in mtimes.items():
            self.assertEqual(os.stat(p).st_mtime_ns, t, f"se recalculó una unidad terminada: {p}")
        FA.aggregate(root3, sha)
        self.assertEqual(self.agg_bytes(root3), ref)
        self.assertEqual(self.unit_bytes(root3), ref_units)
        self.assertTrue(set(before) <= set(ref_units))
        # reagregar no cambia nada
        FA.aggregate(root3, sha)
        self.assertEqual(self.agg_bytes(root3), ref)
        # el ledger registra todas las unidades terminadas
        with open(os.path.join(root3, "ledger.jsonl"), encoding="utf-8") as fh:
            done = {json.loads(l)["unit"] for l in fh if '"unit_done"' in l}
        self.assertEqual(len(done), len(FE.read_plan(root3, sha)["units"]))

    def test_processing_order_does_not_change_units(self):
        ref_root, sha = self.new_plan("order_ref")
        self.assertEqual(FE.run(ref_root, sha), FE.EXIT_OK)
        ref_units = self.unit_bytes(ref_root)
        root, _ = self.new_plan("order_alt")
        plan = FE.read_plan(root, sha)
        units = plan["units"]
        # primero la segunda mitad (simulada borrando la primera tras una pasada completa)
        self.assertEqual(FE.run(root, sha), FE.EXIT_OK)
        for u in units[:len(units) // 2]:
            for p in FE.unit_paths(root, u["unit_id"]):
                os.remove(p)
        self.assertEqual(FE.run(root, sha), FE.EXIT_OK)
        self.assertEqual(self.unit_bytes(root), ref_units)

    def test_corrupt_unit_is_redone(self):
        root, sha = self.new_plan("corrupt")
        self.assertEqual(FE.run(root, sha), FE.EXIT_OK)
        ref = self.unit_bytes(root)
        u = FE.read_plan(root, sha)["units"][0]
        npz, _ = FE.unit_paths(root, u["unit_id"])
        with open(npz, "r+b") as fh:
            fh.seek(100)
            fh.write(b"XXXX")
        with self.assertRaises(FA.IncompleteRun):
            FA.aggregate(root, sha)
        self.assertEqual(FE.run(root, sha), FE.EXIT_OK)
        self.assertEqual(self.unit_bytes(root), ref)

    def test_aggregate_contents(self):
        root, sha = self.new_plan("contents")
        self.assertEqual(FE.run(root, sha), FE.EXIT_OK)
        FA.aggregate(root, sha)
        with open(os.path.join(root, "aggregate", "summary.json"), encoding="utf-8") as fh:
            summ = json.load(fh)
        plan = FE.read_plan(root, sha)
        n_a = sum(g["half"] == "A" for g in plan["games"])
        self.assertEqual(summ["sets"]["V_a"], n_a)
        self.assertEqual(summ["sets"]["V_a"] + summ["sets"]["V_b"], len(plan["games"]))
        kinds = {(s["eval_id"], s["quantity"]) for s in summ["summaries"]}
        for key in (("q", "controller_nll"), ("w0", "action_error"), ("pq", "action_nll"), ("w1", "action_error"),
                    ("dir", "action_error"), ("table", "risk_coverage"), ("table", "backoff_error")):
            self.assertIn(key, kinds)
        rc = [s for s in summ["summaries"] if s["kind"] == "rc" and s["set"] == "all"][0]
        self.assertEqual(len(rc["by_threshold"]), len(FC.TAU_GRID))
        with open(os.path.join(root, "aggregate", "manifest.json"), encoding="utf-8") as fh:
            man = json.load(fh)
        for name, digest in man["files"].items():
            self.assertEqual(FC.sha256_file(os.path.join(root, "aggregate", name)), digest)


class TestAnchorsAndHalves(unittest.TestCase):
    def test_anchor_rule_stable_bounded_nested(self):
        sha = "ab" * 20
        a = FC.select_anchors(sha, 2000, 256, h_max=19)
        self.assertTrue(np.array_equal(a, FC.select_anchors(sha, 2000, 256, h_max=19)))
        self.assertEqual(len(np.unique(a)), 256)
        self.assertTrue((np.diff(a) > 0).all())
        self.assertGreaterEqual(a.min(), 15)                 # historia completa de 16 frames
        self.assertLessEqual(a.max() + 19, 2000 - 1)          # f+19 dentro de la partida
        big = FC.select_anchors(sha, 2000, 1024, h_max=19)
        self.assertTrue(set(a) <= set(big))                   # m=256 ⊂ m=1.024
        expected = sorted(range(15, 2000 - 19), key=lambda f: hashlib.sha256(
            f"{FC.DEFAULT_ANCHOR_SALT}|{sha}|{f}".encode()).hexdigest())[:256]
        self.assertTrue(np.array_equal(a, np.sort(expected)))
        self.assertFalse(np.array_equal(a, FC.select_anchors("cd" * 20, 2000, 256, h_max=19)))

    def test_legacy_rule_reproduces_cal_checkpoint_eval(self):
        import cal_checkpoint_eval as CE
        game = dict(sha1="a" * 40, n=1000)
        self.assertTrue(np.array_equal(CE.select_anchors(game, 256),
                                       FC.select_anchors(game["sha1"], 1000, 256, FC.LEGACY_ANCHOR_SALT, 16, 13)))

    def test_too_short_game_raises(self):
        with self.assertRaises(ValueError):
            FC.select_anchors("a" * 40, 100, 256)

    def test_unit_seed_does_not_depend_on_order(self):
        s1 = FC.unit_seed(20261121, ["x", "y"], "a" * 40, "q", 0)
        self.assertEqual(s1, FC.unit_seed(20261121, ["x", "y"], "a" * 40, "q", 0))
        self.assertNotEqual(s1, FC.unit_seed(20261121, ["x", "y"], "a" * 40, "q", 1))

    def test_val_halves_on_real_index(self):
        path = os.path.join(E.DATA, "cache", "e1_v1_trval", "index.json")
        if not os.path.exists(path):
            self.skipTest("sin caché train/val local")
        with open(path, encoding="utf-8") as fh:
            idx = json.load(fh)
        self.assertFalse(idx.get("contains_test"))
        val = [g["sha1"] for g in idx["games"] if g["split"] == "val"]
        halves = [FC.val_half(s) for s in val]
        self.assertEqual((halves.count("A"), halves.count("B")), FC.VAB_EXPECTED)
        import cal_checkpoint_eval as CE
        expl = [FC.val_half(s) for s in CE.SELECTED_SHA1]
        self.assertEqual((expl.count("A"), expl.count("B")), (11, 13))

    def test_npz_bytes_deterministic(self):
        arrs = dict(b=np.arange(5, dtype=np.int64), a=np.ones(3, np.float32))
        self.assertEqual(FC.npz_bytes(arrs), FC.npz_bytes(dict(reversed(list(arrs.items())))))
        back = FC.load_npz_bytes(FC.npz_bytes(arrs))
        self.assertTrue(np.array_equal(back["b"], arrs["b"]))


if __name__ == "__main__":
    unittest.main()
