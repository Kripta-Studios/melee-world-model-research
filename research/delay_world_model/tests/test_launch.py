"""Synthetic supervisor/worker boundary. No subprocess, SIM, real registry or weights."""
import dataclasses
import os
import socket
import sys

import pytest

from farm import run
from dwm import contract as rules
from dwm.eval import prereg
from dwm.farm import campaign, integrity, launch, supervisor as sup
from dwm.registry import access, gates, runtime
from dwm.registry.records import append, canonical, file_sha, publication, records, sha, utc


def _arguments(c, path):
    return dict(a=run.Player.parse(c["a"]), b=run.Player.parse(c["b"]), games=c["games"],
                lanes=c["lanes"], seed=c["seed0"], ucf=True, check=False, first=0, graph=False,
                stages=run.STAGES, campaign_seed=c["campaign_seed"], out=path,
                meta=path / "manifest.json" if path else None, telemetry=c["telemetry"])


def _technical():
    return _arguments(dict(a="faynt:10M-Arena,delay=0,own=1,pseed=1,tape=1/FOX",
                           b="scripted:neutral/FOX", games=2, lanes=2, seed0=20008,
                           campaign_seed=1, telemetry=False), None)


def _rows(fake_results, ctx):
    rows = list(fake_results.rows(ctx.cell, ctx.attempt_id))
    for r in rows:
        roles = {"policy": sha(["policy", r["seed"]])}
        if ctx.cell["rival_id"] in ("arena", "base"):
            roles["rival"] = sha(["rival", r["seed"]])
        r["telemetry"]["rng_roles"] = roles
        r["rng_sig"] = sha(roles)
    return rows


def _finish(ctx, rows):
    return launch.finish(ctx, rows, frames=sum(row["physical_frames"] for row in rows), wall_s=2.)


def _persist(path, rows):
    publication(path / "results.jsonl", b"".join(canonical(row) + b"\n" for row in rows))


@pytest.fixture
def ready(isolated, monkeypatch):
    """Keep normal construction, seals, inventory, gates and resource checks."""
    reg = isolated["DWM_REG"]
    append(reg / "task_log.jsonl", dict(task="T-F0-07", estado="DONE"))
    g = isolated["G"]
    md = g / "melee-llm-dwm"
    monkeypatch.setenv("MD", str(md))
    monkeypatch.setenv("MELEE_LLM_LIVE", str(md))
    for suffix in ("Arena", "Base"):
        weights = md / "vendor/Faynt-Tournament/weights" / ("Faynt-10M-" + suffix)
        publication(weights / "model.bin", suffix.encode())
    models, cache = g / "weights/phillip", g / "dwm-phillip-batched"
    monkeypatch.setenv("FARM_PHILLIP_BATCHED", str(cache))
    vendor = md / "vendor/slippi-ai"
    hashes = {}
    for key in ("eval_lib.py", "nametags.py"):
        publication(vendor / "slippi_ai" / key, key.encode())
        hashes[key] = file_sha(vendor / "slippi_ai" / key)
    (vendor / "models").symlink_to(models, target_is_directory=True)
    entries = {}
    for name in (*rules.RESERVED_NAMES, "plat", "fox_d18_vs_yoshi_v3"):
        src, dst = models / (name + ".onnx"), cache / (name + ".onnx")
        publication(src, name.encode())
        publication(dst, ("batched " + name).encode())
        profile = dict(agent_name=name, console_delay=0, temperature=1.)
        entries[name] = dict(delay=21 if name == "plat" else 18, profile=profile, profile_sha256=sha(profile),
                             sha256=file_sha(src), batched_sha256=file_sha(dst), vendor_sha256=hashes,
                             character="FOX", reserved=name in rules.RESERVED_NAMES,
                             method="handshake", source="RemoteBrain.delay", games=0)
    publication(reg / "rivals.json", canonical(entries))
    rev = {k: sha(k) for k in ("code_rev", "sim_rev", "sim_binary_sha", "adapter_rev", "env", "data_sha")}
    monkeypatch.setattr(campaign, "revisions", lambda: rev)
    monkeypatch.setattr(gates, "code_revision", lambda: rev["code_rev"])
    commands = {}
    monkeypatch.setattr(gates, "commands", lambda: commands)
    monkeypatch.setattr(launch, "getppid", os.getpid)
    monkeypatch.setattr(runtime, "owns_process", lambda pid, path: pid == os.getpid() and path.is_dir())
    monkeypatch.setattr(runtime, "preflight", lambda *a, **k: pytest.fail("worker repeated parent preflight"))

    def prepare(exp="F0-smoke"):
        if exp == "F5-Y":
            append(access.access_log(), dict(event="open", stop="STOP-A"))
            panel = [dict(arm="A", d=0, rival="anti_yoshi", seed0=34000)]
            publication(integrity.experiment(exp) / "design.json", canonical(dict(yoshi_panel=panel)))
        for gate in gates.required(exp):
            commands[gate] = "synthetic " + gate
            append(gates.gate_log(), dict(gate=gate, command=commands[gate], passed=True,
                                          code_rev=rev["code_rev"], DWM_ARMS="A,A0,N2"))
        contract = campaign.build(exp)
        prereg.build(exp)
        return sup.run_root(exp), contract
    return prepare


@pytest.fixture
def attempt(ready):
    """A fresh attempt for isolated rejection tests. End-to-end tests use run_cells."""
    root, contract = ready()
    key, c = next(iter(contract["cells"].items()))
    path = sup.attempt_path(root, key, 1)
    path.mkdir(parents=True)
    sup.write_state(root, "running")
    sup.immutable(root / "manifest.json", canonical(dict(contract=contract, sha256=sha(contract), jobs=1)))
    info = dict(jobs=1, workers=1, nvidia_smi="synthetic", python=sys.version.split()[0])
    manifest = dict(cell=c, cell_id=key, attempt_id=1, jobs=1, utc=utc(), host=socket.gethostname(),
                    env_info=info, exec_mode=c["exec_mode"], code_rev=c["code_rev"], adapter_rev=c["adapter_rev"],
                    data_sha=c["data_sha"], rival_sha=c["rival_sha"], rng=c["rng"],
                    sim_rev=c["sim_rev"], module_sha=c["module_sha"])
    publication(path / "manifest.json", canonical(manifest))
    publication(path / "worker.pid", f"{os.getpid()}\n".encode())
    return _arguments(c, path)


@pytest.mark.parametrize("exp", ["F0-smoke", "F0a", "F0c", "F5-Y"])
def test_launch_in_real_supervisor_and_retry(ready, fake_results, exp):
    root, contract = ready(exp)
    seen = []

    def runner(path, cell, attempt):
        publication(path / "worker.pid", f"{os.getpid()}\n".encode())
        ctx = launch.guard(**_arguments(cell, path))
        assert ctx.cell == cell and ctx.out == path and not ctx.technical
        assert ctx.allow_own0 == (exp == "F0a" and cell["own"] == 0)
        assert ctx.policy_side == ("a" if cell["orientation"] == "AB" else "b")
        rows = _rows(fake_results, ctx)
        original = (path / "manifest.json").read_bytes()
        if exp == "F0-smoke" and attempt == 1:
            _persist(path, rows[:-1])
            with pytest.raises(ValueError):
                _finish(ctx, rows)
            assert not (path / "summary.json").exists()
            return 1
        if exp in ("F0c", "F5-Y"):
            name = campaign.EXTERNAL.get(cell["rival_id"], cell["rival_id"])
            profile = integrity.strict_json((access.registry() / "rivals.json").read_bytes())[name]["profile"]
            seats = [(i, 2 - i % 2 if ctx.policy_side == "a" else 1 + i % 2) for i in range(cell["games"])]
            greeting = dict(delay=cell["rival_delay"], profile=profile, seed=cell["seed0"], seats=seats)
            with pytest.raises(ValueError, match="handshake"):
                _finish(ctx, rows)
            for wrong in (dict(delay=0), dict(seed=0), dict(profile={}), dict(seats=seats[::-1]),
                          dict(sha256=sha("foreign"))):
                with pytest.raises(ValueError):
                    launch.check_rival(ctx, **dict(greeting, **wrong))
            launch.check_rival(ctx, **greeting)
        else:
            launch.check_rival(ctx, delay=cell["rival_delay"])
        _persist(path, rows)
        result = _finish(ctx, rows)
        assert result["manifest_sha256"] == file_sha(path / "manifest.json")
        assert result["results_sha256"] == file_sha(path / "results.jsonl")
        assert (path / "manifest.json").read_bytes() == original
        assert integrity.complete(path, cell)
        with pytest.raises(FileExistsError):
            _finish(ctx, rows)
        seen.append((ctx.cell_id, attempt))
        return 0

    sup.run_cells(root, contract, 1, runner)
    assert sup.verify(root, contract)
    assert {k for k, _ in seen} == set(contract["cells"])
    if exp == "F0-smoke":
        assert seen[0][1] == 2 and [a["status"] for a in sup.attempts(root)] == ["FAILED", "COMPLETE"]
    assert sup.collect(root, contract, root / "rows.jsonl") == sum(c["games"] for c in contract["cells"].values())


@pytest.mark.parametrize("wrong", [
    dict(out=None), dict(meta=None), dict(ucf=False), dict(check=True), dict(telemetry=False),
    dict(graph=True), dict(first=1), dict(workers=2), dict(campaign_seed=True), dict(seed=20009),
    dict(stages=["BATTLEFIELD"]), dict(games=2, lanes=2), dict(lanes=2),
    dict(a=run.Player.parse("faynt:10M-Arena,delay=0,own=0,pseed=1,tape=1/FOX")),
    dict(b=run.Player.parse("scripted:neutral/FOX")),
])
def test_launch_rejects_modified_cli(attempt, wrong):
    with pytest.raises(ValueError):
        launch.guard(**dict(attempt, **wrong))


def test_launch_rejects_foreign_pid_paths_and_existing_attempt(attempt, isolated, monkeypatch):
    path = attempt["out"]
    with pytest.raises(ValueError):
        launch.guard(**dict(attempt, a=dataclasses.replace(attempt["a"], spec="faynt:foreign")))
    alias = isolated["DWM_RUNS"] / "alias"
    alias.symlink_to(path, target_is_directory=True)
    with pytest.raises(ValueError):
        launch.guard(**dict(attempt, out=alias, meta=alias / "manifest.json"))
    with monkeypatch.context() as m:
        m.setattr(runtime, "owns_process", lambda *args: False)
        with pytest.raises(ValueError, match="active worker"):
            launch.guard(**attempt)
    publication(path / "results.jsonl", b"")
    with pytest.raises(ValueError, match="already used"):
        launch.guard(**attempt)
    (path / "worker.pid").write_text("0\n")
    with pytest.raises(ValueError, match="active worker"):
        launch.guard(**attempt)


@pytest.mark.parametrize("change", ["cell", "attempt", "jobs", "root", "duplicate", "changed"])
def test_launch_binds_all_manifests(attempt, fake_results, change):
    ctx = launch.guard(**attempt)
    path = ctx.out
    meta = path.parent.parent / "manifest.json" if change == "root" else attempt["meta"]
    doc = integrity.strict_json(meta.read_bytes())
    if change == "cell":
        doc["cell"]["rival_sha"] = sha("other")
    elif change == "attempt":
        doc["attempt_id"] = True
    elif change == "jobs":
        doc["env_info"]["workers"] = 2
    elif change == "root":
        doc["sha256"] = sha("fake")
    elif change == "changed":
        doc["rng"]["batch"] = 1
    meta.write_bytes(canonical(doc) if change != "duplicate" else b'{"a":0,"a":1}')
    with pytest.raises(ValueError):
        launch.guard(**attempt)
    if change == "changed":
        rows = _rows(fake_results, ctx)
        _persist(path, rows)
        with pytest.raises(ValueError, match="changed worker manifest"):
            _finish(ctx, rows)
        assert not (path / "summary.json").exists()


def test_launch_refuses_stale_weights_gates_prereg_and_reserved_hash(attempt, isolated):
    root = isolated["G"]
    cell = launch.guard(**attempt).cell
    reg = access.registry()
    path = reg / "rivals.json"
    registered = integrity.strict_json(path.read_bytes())
    path.write_bytes(canonical(dict(registered, renamed=dict(sha256=cell["rival_sha"], reserved=True))))
    with pytest.raises(access.AccessDenied, match="STOP-10"):
        launch.guard(**attempt)
    path.write_bytes(canonical(registered))
    (root / "melee-llm-dwm/vendor/Faynt-Tournament/weights/Faynt-10M-Base/model.bin").write_bytes(b"other")
    with pytest.raises(ValueError, match="differs"):
        launch.guard(**attempt)
    append(gates.gate_log(), dict(gate="G-RNG", command="synthetic G-RNG", code_rev=cell["code_rev"], passed=False))
    with pytest.raises(RuntimeError, match="G-RNG"):
        launch.guard(**attempt)
    (integrity.experiment("F0-smoke") / "PREREG.md").write_bytes(b"other")
    with pytest.raises(FileExistsError, match="sealed"):
        launch.guard(**attempt)


def test_launch_rejects_inconsistent_results_before_summary(attempt, fake_results):
    ctx = launch.guard(**attempt)
    for bad in (dict(seed=40000), dict(rng_sig=sha("other")), dict(telemetry={}), dict(traj_hash="bad"),
                dict(score=1), dict(a_port=2), dict(status="partial"), dict(physical_frames=0)):
        rows = _rows(fake_results, ctx)
        rows[0].update(bad)
        with pytest.raises(ValueError):
            _finish(ctx, rows)
        assert not (ctx.out / "summary.json").exists()


def test_launch_determinism_is_separate_and_guarded(isolated, monkeypatch, fake_results):
    calls = []
    monkeypatch.setattr(runtime, "preflight", calls.append)
    monkeypatch.setattr(gates, "check", lambda exp: pytest.fail("gate cycle"))
    monkeypatch.setattr(campaign, "load_contract", lambda exp: pytest.fail("trial read a campaign"))
    args = _technical()
    with pytest.raises(ValueError, match="supervisor"):
        launch.guard(**args)
    with pytest.raises(access.AccessDenied, match="T-F0-07"):
        launch.determinism(**args)
    assert calls == []
    append(isolated["DWM_REG"] / "task_log.jsonl", dict(task="T-F0-07", estado="DONE"))
    for wrong in (dict(seed=20009), dict(campaign_seed=2), dict(workers=2), dict(first=1),
                  dict(games=8, lanes=8), dict(out=isolated["DWM_RUNS"]), dict(meta="manifest.json"),
                  dict(b=run.Player.parse("scripted:walk/FOX")), dict(graph=True)):
        with pytest.raises(ValueError):
            launch.determinism(**dict(args, **wrong))
    for telemetry in (False, True):
        ctx = launch.determinism(**dict(args, telemetry=telemetry))
        assert ctx.technical and not ctx.allow_own0 and ctx.out is None
        assert _finish(ctx, _rows(fake_results, ctx)) is None
    assert calls == [1, 1]
    assert not list(isolated["DWM_RUNS"].iterdir())
    assert [(r["resource"], r["seed0"], r["games"]) for r in records(access.access_log())] == [
        ("F0-smoke", 20008, 2), ("F0-smoke", 20008, 2)]


def test_launch_cli_cannot_request_trial(isolated, monkeypatch):
    args = _technical()
    argv = ["farm.run", args["a"].name, args["b"].name, "--games", "2", "--lanes", "2",
            "--no-graph", "--dwm", "--seed", "20008", "--campaign-seed", "1"]
    monkeypatch.setattr(launch, "determinism", lambda *a, **k: pytest.fail("CLI entered a trial"))
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="supervisor"):
        run.main()
    for switch in ("--trial", "--_trial", "--determinism"):
        monkeypatch.setattr(sys, "argv", [*argv, switch])
        with pytest.raises(SystemExit) as exc:
            run.main()
        assert exc.value.code == 2
