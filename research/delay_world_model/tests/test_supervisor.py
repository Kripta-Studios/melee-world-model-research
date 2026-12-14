"""T-SUP-01..10, T-RNG-02, T-RES-01, T-CAMP-01. All jobs are local fakes."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import pytest

from dwm import contract as rules
from dwm.eval import prereg
from dwm.farm import campaign, integrity, supervisor as sup
from dwm.farm.design import IDS, design, seed_group
from dwm.registry import access, gates, runtime
from dwm.registry.records import append, canonical, records, sha, utc


@pytest.fixture
def cell(make_contract):
    return next(iter(make_contract()["cells"].values()))


def test_cell_needs_exact_distinct_seeds(tmp_path, cell, fake_results):
    fake_results(tmp_path, cell)
    assert integrity.complete(tmp_path, cell)
    for count in (49, 48, 47, 0):
        fake_results(tmp_path, cell, mutate=lambda r: r.__setitem__(slice(None), [r[0]]*count))
        assert not integrity.complete(tmp_path, cell)
    fake_results(tmp_path, cell, mutate=lambda rows: rows[-1].update(seed=999))
    assert not integrity.complete(tmp_path, cell)


@pytest.mark.parametrize("bad", [dict(a="wrong"), dict(b="wrong"), dict(stage="OTHER"), dict(a_port=2),
                                  dict(ucf=False), dict(b_char="YOSHI"), dict(attempt_id=2),
                                  dict(rival_delay=42), dict(exec_mode="sim-graph")])
def test_cell_checks_specs_stage_port(tmp_path, cell, fake_results, bad):
    fake_results(tmp_path, cell, mutate=lambda r: r[0].update(**bad))
    assert not integrity.complete(tmp_path, cell)


@pytest.mark.parametrize("malformed", [b"{", b"\n", b'{"a":1,"a":2}\n', b"null\n", b"\xff"])
def test_malformed_line_invalidates(tmp_path, cell, fake_results, malformed):
    fake_results(tmp_path, cell)
    with (tmp_path / "results.jsonl").open("ab") as dst:
        dst.write(malformed)
    assert not integrity.complete(tmp_path, cell)


def test_failed_twice_marks_campaign_incomplete(isolated, make_contract, fake_results):
    contract = make_contract("F0-smoke")
    root = sup.run_root("F0-smoke")
    calls = []
    def fail(path, cell, attempt):
        calls.append(attempt)
        fake_results(path, cell, attempt, mutate=lambda r: r.pop())
        return int(attempt == 1)
    with pytest.raises(RuntimeError, match="campaña incompleta"):
        sup.run_cells(root, contract, 1, fail)
    assert sup.state_of(root) == "failed"
    assert calls == [1, 2]
    attempts = sup.attempts(root)
    assert [a["status"] for a in attempts] == ["FAILED", "FAILED"]
    assert all("results.jsonl" in a["hashes"] for a in attempts)
    assert len(list(root.glob("*/attempt-*/results.jsonl"))) == 2
    with pytest.raises(RuntimeError, match="incompleta"):
        sup.wait(root)
    with pytest.raises(RuntimeError):
        sup.run_cells(root, contract, 1, fail)
    assert calls == [1, 2]
    # Exercise the actual console entry point and verify its exit status.
    integrity.sealed(integrity.experiment("F0-smoke"), "contract.sha256", {"contract.json": canonical(contract)})
    append(isolated["DWM_REG"] / "task_log.jsonl", dict(task="T-F0-07", estado="DONE"))
    result = subprocess.run([sys.executable, "-m", "dwm.farm.supervisor", "wait", "--exp", "F0-smoke"],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode and "campaña incompleta" in result.stderr and "cola completa" not in result.stdout


def test_d0_cells_have_own1(make_contract):
    for exp in ("F0-smoke", "F0-profile", "F0a", "F0b", "F0c", "F3a", "F3b", "SIMTRAJ", "F5-3"):
        for cell in make_contract(exp)["cells"].values():
            if cell["delay_D"] == 0:
                spec = cell["a"] if cell["orientation"] == "AB" else cell["b"]
                if exp == "F0a" and cell["own"] == 0:
                    assert "delay=0,own=0" in spec
                    assert cell["arm"] == "A"
                else:
                    assert "delay=0,own=1" in spec
            if cell["rival_id"] == "arena":
                assert "delay=0,own=1" in cell["b"]


def test_seed_ranges_enforced(isolated):
    path = Path.home() / "melee-farm/w/research/plan_sota_melee/00_INDICE.md"
    lines = path.read_text().split("### 6.5")[1].split("### 6.6")[0]
    ranges = [(int(a), int(b)) for a,b in re.findall(r"^\| (\d+)–(\d+) \|", lines, re.M)]
    assert sorted(rules.SEED_RANGES.values()) == sorted(ranges)
    assert all(a <= b and b < c for (a,b), (c,d) in zip(sorted(ranges), sorted(ranges)[1:]))
    for group, (lo, hi) in rules.SEED_RANGES.items():
        for start, n in [(lo-1, 1), (hi, 2), (lo, 0)]:
            with pytest.raises(access.AccessDenied):
                access.require_seeds(group, start, n, phase="unit")
    for group in ("historical", "historical_smoke", "historical_scale", "gap"):
        with pytest.raises(access.AccessDenied):
            access.require_seeds(group, 10000, 48, phase="unit")
    with pytest.raises(access.AccessDenied, match="T-F0-07"):
        access.require_seeds("F0-smoke", 20008, 8, phase="unit")
    cells = design("SIMTRAJ")
    assert sorted(i for c in cells for i in range(c.start, c.start+c.count)) == list(range(31000, 31432))
    for c in cells:
        i = rules.D_TRAIN.index(c.d)
        assert c.start == (31000+48*i if c.split == "train" else 31288+24*i) + c.count*(c.rival == "plat")


def test_collect_excludes_partial_and_writes_last(isolated, make_contract, fake_results):
    root, contract = sup.run_root("F0b"), make_contract("F0b")
    first = next(iter(contract["cells"]))
    def partial(path, cell, attempt):
        if integrity.cell_id(cell) == first:
            return fake_results(path, cell, attempt, mutate=lambda r: r.pop())
        return fake_results(path, cell, attempt)
    with pytest.raises(RuntimeError):
        sup.run_cells(root, contract, 1, partial)
    out = root / "rows.jsonl"
    assert not out.exists()
    assert sup.collect(root, contract, out, normalize=lambda r, m: {**r, "key": m["cell_id"]}) == 96
    got = records(out)
    assert set(r["key"] for r in got) == set(contract["cells"]) - {first}
    assert got[-1]["key"] == list(contract["cells"])[-1]
    assert len(sup.attempts(root)) == 4


def test_resume_preserves_complete_and_retries_partial(isolated, make_contract, fake_results):
    root, contract = sup.run_root("F0a"), make_contract()
    seen = []
    def retry(path, cell, attempt):
        seen.append((integrity.cell_id(cell), attempt))
        if attempt == 1:
            return fake_results(path, cell, attempt, mutate=lambda r: r.pop())
        return fake_results(path, cell, attempt)
    sup.run_cells(root, contract, 2, retry)
    assert sup.state_of(root) == "complete" and len(seen) == 12
    before = sorted(seen)
    sup.run_cells(root, contract, 2, retry)
    assert sorted(seen) == before
    assert sup.verify(root, contract)
    victim = next(root.glob("*/attempt-2/results.jsonl"))
    with victim.open("ab") as dst:
        dst.write(b"bad")
    with pytest.raises(ValueError, match="changed"):
        sup.verify(root, contract)


def test_cell_id_is_sha_of_canonical_contract(cell):
    digest = integrity.cell_id(cell)
    as_text = json.dumps(cell, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(as_text.encode()).hexdigest() == digest
    for field in ("code_rev", "ckpt_sha", "seed0", "orientation", "rival_sha", "rng",
                  "module_sha", "design_D", "ucf", "sim_rev", "adapter_rev", "pair_group"):
        altered = deepcopy(cell)
        altered[field] = "changed"
        assert integrity.cell_id(altered) != digest
    assert integrity.cell_id(dict(reversed(list(cell.items())))) == digest


def test_supervisor_never_touches_foreign_dirs(isolated, make_contract, fake_results):
    g = isolated["G"]
    for folder in ("melee-llm", "sweep_1812"):
        other = g / folder
        other.mkdir()
        with pytest.raises(ValueError):
            sup.run_cells(other / "F0a", make_contract(), 1, fake_results)
        assert not list(other.iterdir())
        escape = isolated["DWM_RUNS"] / folder
        escape.symlink_to(other, target_is_directory=True)
        with pytest.raises(ValueError):
            sup.run_cells(escape, make_contract(), 1, fake_results)
        assert not runtime.owns_process(os.getpid(), other)
        assert not list(other.iterdir())
    with pytest.raises(ValueError):
        sup.run_root("../sweep_1812")
    with pytest.raises(ValueError):
        integrity.experiment("../melee-llm")


def test_status_hides_scores(isolated, make_contract, fake_results):
    root, contract = sup.run_root("F0b"), make_contract("F0b")
    key, cell = next(iter(contract["cells"].items()))
    directory = sup.attempt_path(root, key, 1)
    directory.mkdir(parents=True)
    fake_results(directory, cell, mutate=lambda r: r.pop())
    got = sup.status(root, contract)
    assert got["progress"][key] == {"finished":47,"total":48}
    assert not any(word in json.dumps(got) for word in ("score", "stocks", "wins", "pct", "timeout", "margin"))
    assert set(got) == {"progress", "state"}


def test_group_sizes_match_block_mode(make_contract):
    expected = {"F0-smoke":8, "F0-profile":336, "F0a":288, "F0b":144, "F0c":192, "SIMTRAJ":432,
                "F3a":576, "F3a-amp":192, "F3a-q":192, "F4a":288, "F3b":1152, "F3b-amp":384,
                "F3b-alt":192, "F4b":672, "F4c":384, "F4d":384, "F4e":144, "F4f-eval":192,
                "F5-1":1440, "F5-2":1728, "F5-3":2736, "F5-N2":96, "F6-1":4224, "F6-2":384,
                "F6-C":2736, "F6-R":2688, "F4c-collect":48, "F4d-collect":48, "F5-Y":96}
    assert set(expected) == set(IDS) == set(gates_exp())
    for exp, total in expected.items():
        options = {}
        if exp.endswith("-collect"):
            options["collection"] = [dict(arm="P" if exp == "F4d-collect" else "CDAG",
                                          d=2, rival="base", seed0=31480 if exp == "F4d-collect" else 31432)]
        if exp == "F5-Y":
            options["yoshi_panel"] = [dict(arm="A", d=0, rival="anti_yoshi", seed0=34000)]
        contract = make_contract(exp, **options)
        assert sum(c["games"] for c in contract["cells"].values()) == total
        for c in contract["cells"].values():
            assert integrity.group_size(c) == (c["games"], c["lanes"])
            assert c["seed_group"] == seed_group(exp)
            with pytest.raises(ValueError):
                integrity.validate_cell(dict(c, lanes=c["lanes"] + 1))
        spec = prereg.specification(contract, {})
        assert spec["games"] == total and spec["contrasts"] is not None
    short = make_contract("F6-1", **{"C*":"CQ-full"})
    assert sum(c["games"] for c in short["cells"].values()) == 3648
    hist = dict(exp_id="hist_e41", block_mode="hist_e41", games=64, lanes=32, workers=1, seed0=0,
                stages=integrity.STAGES, ucf=True, label="exploratorio", orientation="AB")
    integrity.validate_cell(hist)
    with pytest.raises(ValueError):
        integrity.validate_cell(dict(hist, lanes=64))


def gates_exp():
    return [exp for exp in IDS if gates.required(exp)]


def test_reserved_resources_need_opening_line(isolated, make_contract):
    reg = isolated["DWM_REG"]
    append(reg / "task_log.jsonl", dict(task="T-F0-07", estado="DONE"))
    for exp in ("F5-1", "F5-2", "F5-3", "F6-C", "F6-1", "F6-2", "F6-R"):
        with pytest.raises(access.AccessDenied):
            campaign.check_resources(make_contract(exp))
    for group, start in (("F5-1",35000),("F5-3",36000),("F6-C",37000),("F6",40000),("F6-R",42000)):
        with pytest.raises(access.AccessDenied):
            access.require_seeds(group, start, 48, phase="test")
    alias = make_contract("F0c")
    rival = next(iter(alias["cells"].values()))["rival_sha"]
    (reg / "rivals.json").write_bytes(canonical({"other_alias":dict(sha256=rival, reserved=True)}))
    with pytest.raises(access.AccessDenied, match="STOP-10"):
        campaign.check_resources(alias)
    append(reg / "access_log.jsonl", dict(utc=utc(), event="open", stop="STOP-10"))
    campaign.check_resources(alias)
    assert any(r.get("resource")=="reserved_rival" for r in records(access.access_log()))


def test_fallback_is_retained(tmp_path, cell, fake_results):
    fake_results(tmp_path, cell, mutate=lambda r:r[0].update(wm_fail=1,fallback_frames=2))
    assert integrity.read_rows(tmp_path,cell)[0]["wm_fail"] == 1


def test_camp_script_stops_on_first_failure(isolated, tmp_path, make_contract):
    script = Path(os.environ["DWM"]) / "scripts/camp.sh"
    sandbox = tmp_path / "toy-camp"
    scripts = sandbox / "scripts"
    scripts.mkdir(parents=True)
    for name in ("check_env", "mem_guard", "launch_bg", "pull_results"):
        (scripts / (name + ".sh")).write_text(f'echo "{name}" >> "$TRACE"\n')
    trace = sandbox / "steps"
    stub = sandbox / "fake-python"
    toy = sandbox / "source.json"
    toy.write_bytes(canonical(make_contract()))
    stub.write_text(f"#!{sys.executable}\n" + """
import json,os,sys
from pathlib import Path
from dwm.farm import campaign
from dwm.eval import prereg
module, action = sys.argv[2].rsplit('.',1)[1], sys.argv[3]
name=module+"-"+action
with Path(os.environ["TRACE"]).open("a") as out:
    print(name,file=out)
if name=="campaign-build":
    campaign.revisions = lambda: {}
    campaign.Inventory = lambda: None
    campaign.construct = lambda *a: json.loads(Path(os.environ["TOY"]).read_text())
    campaign.build("F0a")
if name=="prereg-build":
    prereg.build("F0a")
if name=="prereg-verify":
    prereg.verify("F0a")
if name=="supervisor-status":
    print(os.environ.get("STATE","new"))
if name==os.environ.get("FAIL"):
    raise SystemExit(4)
""")
    stub.chmod(0o700)

    def invoke(prepare=False, **opts):
        trace.write_text("")
        args = ["--prepare", "F0a"] if prepare else ["F0a", "1"]
        proc = subprocess.run(["bash",script,*args], cwd=sandbox, text=True, capture_output=True,
             env=dict(os.environ,DWM=str(sandbox),PY=str(stub),TRACE=str(trace),TOY=str(toy),**opts))
        return proc, trace.read_text().splitlines()

    proc, seen = invoke(True)
    assert proc.returncode == 0, proc.stderr
    assert seen == ["check_env","campaign-build","prereg-build"]
    root = integrity.experiment("F0a")
    files = ("contract.json", "contract.sha256", "PREREG.md", "prereg.json", "PREREG.sha256")
    before = {name: ((root/name).read_bytes(),(root/name).stat().st_mtime_ns) for name in files}
    proc, _ = invoke(True)
    assert proc.returncode == 0, proc.stderr
    toy.write_bytes(canonical(dict(make_contract(), changed=True)))
    proc, seen = invoke(True)
    assert proc.returncode and seen[-1] == "campaign-build"
    assert before == {name: ((root/name).read_bytes(),(root/name).stat().st_mtime_ns) for name in files}
    proc, seen = invoke(FAIL="gates-check")
    assert proc.returncode and seen[-1] == "gates-check" and "mem_guard" not in seen
    proc, seen = invoke(FAIL="supervisor-wait")
    assert proc.returncode and seen[-2:] == ["launch_bg","supervisor-wait"]
    proc, seen = invoke(STATE="failed")
    assert proc.returncode and seen[-1] == "supervisor-status"
    proc, seen = invoke(STATE="running")
    assert proc.returncode == 0 and "launch_bg" not in seen
    assert seen[-5:] == ["supervisor-collect", "pull_results", "analyze---rows", "report-build", "report-check"]
    (root / "contract.json").write_text("{}")
    proc, seen = invoke()
    assert proc.returncode and seen == ["check_env", "access-check"]
    assert "FAILED" in proc.stdout or "fall" in proc.stdout.lower()


def test_runtime_blocks_unknown_or_foreign_process(monkeypatch):
    cases = [(1,"",[]), (0,"999 python -m farm.run alpha beta\n",[999])]
    for code, output, expected in cases:
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a,code,stdout=output))
        assert runtime.external_jobs() == expected
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a,2,stdout=""))
    with pytest.raises(RuntimeError, match="unknown"):
        runtime.external_jobs()
