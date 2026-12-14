"""T-RES-02, T-HELD-01, T-SEAL-01 and T-REG-03. No real evaluation data."""
import builtins
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

from dwm import contract
from dwm.registry import access, frozen, gates, report
from dwm.registry.records import records, append, canonical, utc, file_sha


def authorize(key):
    append(access.access_log(), {"utc": utc(), "event":"open", "stop":key, "authority":"synthetic"})


def test_access_guard_blocks_reads_before_stop(isolated, monkeypatch):
    reg = isolated["DWM_REG"]
    path = isolated["DWM_DATA"] / "fake.npy"
    np.save(path, np.arange(9))
    called = []
    original_open, original_load = builtins.open, np.load
    def spy(name, *args, **kwargs):
        if isinstance(name, (str, Path)) and Path(name) == path:
            called.append("open")
        return original_open(name, *args, **kwargs)
    def watch(*args, **kwargs):
        called.append("load")
        return original_load(*args, **kwargs)
    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(np, "load", watch)
    for split in ("val_b", "rpar_val", "V_b", "test", "retired", "independent", "E0", "e0_allowed", "E1", "unknown"):
        with pytest.raises(access.AccessDenied):
            access.load_split(split, np.load, path)
    for d in (3, 8, 18):
        with pytest.raises(access.AccessDenied, match="STOP-5"):
            contract.assert_d_allowed(d, "hist")
            np.load(path)
    assert not called
    def check(split, stop):
        return subprocess.run([sys.executable, "-m", "dwm.registry.access", "check", "--phase", split,
                              "--expect-denied", stop], capture_output=True, text=True)
    assert check("rpar_val", "STOP-B").returncode == 0
    assert check("rpar_val", "STOP-5").returncode != 0
    assert check("F0", "STOP-B").returncode != 0
    (reg / "baselines").mkdir()
    (reg / "baselines/e0_allowed.json").write_text('{"aa":"train","bc":"val_a","bad":"test"}')
    with pytest.raises(access.AccessDenied):
        access.load_split("e0_allowed", np.load, path, game_sha="bad")
    assert not called
    authorize("STOP-B")
    authorize("STOP-5")
    assert check("rpar_val", "STOP-B").returncode != 0
    model = isolated["DWM_CKPT"] / "toy.pt"
    model.write_bytes(b"synthetic-only")
    frozen.write("candidates_stopB", [model])
    with access.joint_closure():
        for name in ("val_b", "rpar_val"):
            count = len(records(access.access_log()))
            np.testing.assert_array_equal(access.load_split(name, np.load, path), np.arange(9))
            history = records(access.access_log())
            assert len(history) == count + 1 and history[-1]["resource"] == name
    with pytest.raises(FileExistsError):
        with access.joint_closure():
            pytest.fail("second V_b pass")
    with pytest.raises(access.AccessDenied):
        access.load_split("val_b", np.load, path)
    assert called.count("load") == 2 and called.count("open") == 2
    for d in (3, 8, 18):
        count = len(records(access.access_log()))
        contract.assert_d_allowed(d, "F5-1")
        assert len(records(access.access_log())) == count + 1
        assert records(access.access_log())[-1]["resource"] == "D_HELD"
    assert access.load_split("e0_allowed", np.load, path, game_sha="aa").shape == (9,)
    for name in ("test", "E0", "E1", "independent", "retired"):
        with pytest.raises(access.AccessDenied):
            access.load_split(name, np.load, path)
    assert called.count("load") == 3


def test_second_tree_cannot_bypass_seal(isolated, tmp_path, monkeypatch):
    expected = isolated["G"] / "w/pilot/e1"
    copy = tmp_path / "duplicate"
    for folder in (expected, copy):
        folder.mkdir(parents=True)
        (folder / "e1common.py").write_text("raise AssertionError('must never execute this file')")
    monkeypatch.delitem(sys.modules, "e1common", raising=False)
    monkeypatch.syspath_prepend(str(expected))
    importlib.invalidate_caches()
    assert access.assert_e1_authority() == expected / "e1common.py"
    monkeypatch.syspath_prepend(str(copy))
    importlib.invalidate_caches()
    with pytest.raises(access.AccessDenied):
        access.assert_e1_authority()
    assert "e1common" not in sys.modules
    fake = tmp_path / "registry"
    fake.mkdir()
    monkeypatch.setenv("DWM_REG", str(fake))
    with pytest.raises(access.AccessDenied):
        access.require("train")
    assert not list(fake.iterdir())


def test_no_held_delays_in_reports_before_stop5(isolated):
    root = isolated["DWM_EXP"] / "F2"
    root.mkdir()
    output = root / "metrics.json"
    for d in (3,8,18):
        for obj in ({"D":d}, {"label":"hist","delay_D":d}, {"metrics":[{"design_D":d}]},
                    {"by_delay":{str(d):{"accuracy":.4}}},{"eval_delays":[1,d]}, {f"D{d}":.2}):
            output.write_bytes(canonical(obj))
            with pytest.raises(access.AccessDenied, match="STOP-5"):
                report.check_no_held(root)
        output.write_bytes(canonical(dict(synthetic=True, D=d)))
        report.check_no_held(root)
    output.write_bytes(canonical({"score":.3, "rival_delay":18, "steps":8, "D":12}))
    report.check_no_held(root)
    output.write_bytes(canonical({"split":"val_b"}))
    with pytest.raises(access.AccessDenied, match="STOP-B"):
        report.check_no_held(root)
    output.write_bytes(canonical({"D":18}))
    authorize("STOP-5")
    report.check_no_held(root)
    with pytest.raises(access.AccessDenied):
        report.check_no_held(root, force=True)


def test_no_held_delays_in_reports_before_stop5_workspace():
    if not access.opened("STOP-5"):
        for directory in Path(os.environ["DWM_EXP"]).iterdir():
            if directory.is_dir() and directory.name.startswith(("F1","F2","F3a","F3b","F4")):
                report.check_no_held(directory)


def test_frozen_models_unchanged(isolated):
    model = isolated["DWM_CKPT"] / "sample.pt"
    model.write_bytes(b"example")
    original = file_sha(model)
    record = isolated["DWM_EXP"] / "models.json"
    record.write_bytes(canonical([dict(path=str(model), sha256=original)]))
    for name in ("candidates_stopB","f3b_students","core_stop5","replicas_F6-R"):
        frozen.write(name, [record])
        assert frozen.verify(name)[str(model)] == original
        with pytest.raises(FileExistsError):
            frozen.write(name, [record])
    model.write_bytes(b"altered")
    with pytest.raises(ValueError, match="mismatch"):
        frozen.verify("core_stop5")
    model.write_bytes(b"example")
    frozen.manifest_path("core_stop5").write_bytes(b"changed")
    with pytest.raises(ValueError, match="altered"):
        frozen.verify("core_stop5")


def test_gates_are_literal_and_missing_gate_fails(isolated, monkeypatch):
    plan = Path.home() / "melee-farm/w/research/plan_sota_melee/07_TESTS.md"
    dest = isolated["G"] / "w/research/plan_sota_melee"
    dest.mkdir()
    (dest / plan.name).write_bytes(plan.read_bytes())
    assert len(gates.commands()) == 25
    with pytest.raises(RuntimeError, match="missing current gates"):
        gates.check("F0a")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a,0,"4 passed, 1 skipped in .1s\n"))
    with pytest.raises(SystemExit):
        gates.run("G-VIGIA")
    assert records(gates.gate_log())[-1]["passed"] is False
    (dest / plan.name).write_text("unregistered content")
    with pytest.raises(ValueError):
        gates.commands()


def test_seeds_registry_matches_all_columns():
    import re
    root = Path(os.environ["G"]) / "w/research"
    source = (root / "plan_sota_melee/00_INDICE.md").read_text().split("### 6.5")[1].split("### 6.6")[0]
    table = re.findall(r"^\| (\d+)–(\d+) \| (.*?) \| (.*?) \|$", source, re.M)
    stored = json.loads((access.registry() / "seeds.json").read_text())
    assert len(table) == len(stored) == len(contract.SEED_RANGES) == 28
    assert {k:tuple(v["range"]) for k,v in stored.items()} == contract.SEED_RANGES
    assert [(int(lo),int(hi),use,opens) for lo,hi,use,opens in table] == sorted(
        (*v["range"],v["use"],v["opens"]) for v in stored.values())
    assert {tuple(row["range"]) for row in stored.values() if row["historical"]} == {
        (0,63), (10000,10199), (20000,20003), (30000,30031)}
    for group in ("historical","historical_smoke","historical_scale"):
        with pytest.raises(access.AccessDenied):
            access.require_seeds(group, contract.SEED_RANGES[group][0], 1, phase="F0")


def test_supervisor_during_gap_blocks_preflight(monkeypatch):
    from dwm.registry import runtime
    monkeypatch.setattr(runtime, "external_jobs", lambda **k: [])
    for rc, msg in ((0,"sweep"), (2,"unknown")):
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a,rc))
        with pytest.raises(RuntimeError, match=msg):
            runtime.preflight()


def test_remote_delay_handshake_without_weights(tmp_path, monkeypatch):
    from farm import remote
    (tmp_path/"probe_delay.py").write_text("""
class Probe:
    from_events = False
    def __init__(self, spec, *args):
        if spec != "legacy": self.delay = int(spec)
    def act(self, frame):
        raise AssertionError("no game frames during inspection")
""")
    monkeypatch.setitem(remote.KINDS, "probe", (sys.executable,tmp_path,"probe_delay:Probe"))
    for name in ("legacy", "17"):
        child = remote.RemoteBrain("probe", name, [(0,1)])
        try:
            assert child.delay == (None if name == "legacy" else 17)
        finally:
            child.close()
        assert child.proc.returncode == 0


def test_rival_audit_matches_alias_and_sha_without_scores():
    from dwm.registry.rival_history import evidence, identifiers
    name = "fox_d18_ditto_v4"
    ident = "f"*64
    universe = {name:dict(sha256=ident, reserved=True)}
    class Restricted(dict):
        def get(self, k, default=None):
            assert k not in ("score", "aggregate", "winner", "stocks")
            return super().get(k, default)
    data = {"alias": list(identifiers(Restricted(games=[Restricted(opponent="phillip:ditto_v4/FOX")]))),
            "hash": list(identifiers(Restricted(rival_sha=ident,a="unknown"))),
            "ignore": list(identifiers(Restricted(result=ident,score=name,opponent="not_ditto_v4"))),
            "no_model": list(identifiers(Restricted(aggregate=ident)))}
    entry = evidence(universe, data)[name]
    assert entry["by_sha"] == ["hash"] and entry["by_name"] == ["alias"]
    assert entry["missing_identity"] == ["no_model"] and entry["review_before_f6"]
    assert evidence(universe, {})[name]["state"] == "desconocido"


def test_phillip_vendor_conditioning_without_games():
    from types import SimpleNamespace
    from farm.phillip import conditioning
    dummy = SimpleNamespace(nametags=SimpleNamespace(DEFAULT_NAME="Master Player"),
                            get_name_from_rl_state=lambda s:s["rl"],
                            get_name_code=lambda s,n:{"Master Player":1,"Chosen":2}[n],
                            rating_from_rl_state=lambda s:s.get("rating"))
    state = {"rl":None,"config":{"embed":{}}}
    name,profile = conditioning(state,dummy,1.0)
    assert name == "Master Player" and profile["name_code"] == 1 and profile["rating"] is None
    state["rl"] = ["Chosen","Master Player"]
    state["config"]["embed"]["with_rating"] = True
    with pytest.raises(ValueError,match="rating"):
        conditioning(state,dummy,1.0)
    state["rating"] = 1750
    name,profile = conditioning(state,dummy,0.9)
    assert name is None and profile == dict(agent_name="Chosen",name_code=2,name_source="rl",
                                           temperature=0.9,console_delay=0,rating=1750)


@pytest.mark.weights
def test_rivals_registry_delay():
    from dwm.registry.rival_history import NAMES, audit
    from dwm.registry.rivals import inspect_one
    records_by_model = json.loads((access.registry()/"rivals.json").read_text())
    assert set(records_by_model) == set(NAMES)
    for name in NAMES:
        metadata = inspect_one(name)
        assert metadata == records_by_model[name]
        from dwm.registry.records import sha
        assert metadata["profile_sha256"] == sha(metadata["profile"])
        if name == "fox_d18_imitation_v3":
            assert metadata["profile"] == dict(agent_name="Master Player", name_code=1,
                      name_source="nametags.DEFAULT_NAME", rating=None,temperature=1.,console_delay=0)
        assert metadata["games"] == 0 and type(metadata["delay"]) is int
        assert metadata["reserved"] == (name in contract.RESERVED_NAMES)
    assert contract.reserved_hashes() == {records_by_model[k]["sha256"] for k in contract.RESERVED_NAMES}
    assert len(contract.reserved_hashes()) == len(contract.RESERVED_NAMES)
    assert audit(records_by_model) == json.loads((access.registry()/"rival_history.json").read_text())
