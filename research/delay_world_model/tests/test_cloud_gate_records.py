"""Synthetic split receipts, subprocesses and gate authority. No worker or GPU."""
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from dwm.cloud import gate_records
from dwm.registry import gates, records, runtime


_SPLIT = ("G-ARNES", "G-RNG", "G-ORACULOS")


def _sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


@pytest.fixture
def trial(isolated, monkeypatch):
    """Use the code catalogue with a private copy of its literal plan rows."""
    catalog = json.loads(Path(gates.__file__).with_name("gate_commands.json").read_text())
    plan = isolated["DWM_REG"].parents[1] / "plan_sota_melee/07_TESTS.md"
    plan.parent.mkdir()
    plan.write_text("".join(f"| **{g}** | synthetic | `{c}` |\n" for g, c in catalog.items()))
    for key in ("DWM", "MD"):
        folder = isolated["G"] / key
        folder.mkdir()
        (folder / "test.py").write_text("value = 1")
        monkeypatch.setenv(key, str(folder))
    monkeypatch.delenv("DWM_ARMS", raising=False)
    lab = SimpleNamespace(
        plan=plan, catalog=catalog, identity=dict(code_rev=records.code_revision(),
                                                inventory_sha256=_sha("inventory"),
                                                image_sha256=_sha("image")),
        root=isolated["G"], calls=[], remote_exit=0, local_exit=0,
        remote="máquina-privada\r\n4 passed, 1 warning in 2530.21s (0:42:10)\r\n",
        local=".... [100%]\n2 passed, 1 deselected in 0.02s\n",
    )

    def invoke(gate, command):
        lab.calls.append(("remote", gate, command))
        proof = dict(lab.identity, gate=gate, command_sha256=_sha(command),
                     stdout_sha256=_sha(lab.remote), exit_code=lab.remote_exit,
                     receipt_sha256=_sha("verified receipt"))
        return lab.remote_exit, lab.remote, proof

    def execute(args, **kw):
        assert args[:-1] == ["bash", "-euo", "pipefail", "-c"]
        assert kw == dict(cwd=str(lab.root / "DWM"), text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        lab.calls.append(("local", args[-1]))
        return subprocess.CompletedProcess(args, lab.local_exit, lab.local)

    def append(path, row):
        assert path == isolated["DWM_REG"] / "test_gates.jsonl"
        with path.open("ab") as stream:
            stream.write(records.canonical(row) + b"\n")

    lab.invoke = invoke
    lab.execute = execute
    monkeypatch.setattr(records, "append", append)
    monkeypatch.setattr(runtime, "preflight", lambda: lab.calls.append(("preflight",)))
    monkeypatch.setattr(subprocess, "run", execute)
    return lab


@pytest.mark.parametrize("gate", _SPLIT)
def test_literal_segments_and_one_local_record(trial, gate):
    command = trial.catalog[gate]
    remote, local = gate_records.segment(command)
    assert remote.startswith("cd $MD && ") and local.startswith("cd $DWM && ")
    assert remote + " && " + local == command
    row = gate_records.run(gate, trial.invoke, identity=trial.identity)
    assert trial.calls == [("preflight",), ("remote", gate, remote), ("preflight",), ("local", local)]
    assert records.records(gates.gate_log()) == [row]
    assert row["command"] == command and row["gate"] == gate and row["fecha_utc"].endswith("Z")
    assert row["DWM_ARMS"] == ("A" if gate == "G-ARNES" else "")
    assert row["identity"] == trial.identity and row["code_rev"] == records.code_revision()
    assert row["exit_code"] == 0 and row["passed"] is True
    assert row["summary"] == [trial.remote.splitlines()[-1], trial.local.splitlines()[-1]]
    assert "máquina-privada" not in json.dumps(row, ensure_ascii=False)
    first, second = row["segments"]
    assert [first["origin"], second["origin"]] == ["runpod", "wsl"]
    assert [first["command_sha256"], second["command_sha256"]] == [_sha(remote), _sha(local)]
    assert [first["stdout_sha256"], second["stdout_sha256"]] == [_sha(trial.remote), _sha(trial.local)]
    assert first["receipt_sha256"] == _sha("verified receipt") and "receipt_sha256" not in second
    assert first["passed"] and second["passed"]


def test_existing_checker_accepts_combined_record_and_obeys_latest_failure(trial):
    for gate in gates.required("F0-profile"):
        if gate in _SPLIT:
            gate_records.run(gate, trial.invoke, identity=trial.identity)
        else:
            records.append(gates.gate_log(), dict(gate=gate, passed=True, command=trial.catalog[gate],
                                                  code_rev=records.code_revision()))
    gates.check("F0-profile")
    trial.remote = "5 passed, 1 skipped in .1s\n"
    gate_records.run("G-RNG", trial.invoke, identity=trial.identity)
    with pytest.raises(RuntimeError, match="missing current gates G-RNG"):
        gates.check("F0-profile")


@pytest.mark.parametrize("side", ["local", "remote"])
@pytest.mark.parametrize("status", ["failed", "error", "errors", "skipped", "xfailed", "xpassed"])
def test_disallowed_status_with_zero_exit_is_a_recorded_failure(trial, status, side):
    setattr(trial, side, f"14 passed, 1 {status} in .2s\n")
    row = gate_records.run("G-ARNES", trial.invoke, identity=trial.identity)
    assert len(row["segments"]) == 2 and row["exit_code"] == 0 and row["passed"] is False
    assert records.records(gates.gate_log()) == [row]


@pytest.mark.parametrize("side", ["remote", "local"])
@pytest.mark.parametrize("missing", ["", "0 passed\n", "worker-name: 5 passed\n", "4 deselected\n"])
def test_extra_pass_line_cannot_cover_missing_segment_summary(trial, side, missing):
    trial.remote = trial.local = "3 passed\n2 passed\n"
    setattr(trial, side, missing)
    row = gate_records.run("G-ORACULOS", trial.invoke, identity=trial.identity)
    assert not row["passed"] and "worker-name" not in json.dumps(row)


@pytest.mark.parametrize("side", ["remote", "local"])
def test_nonzero_exit_returns_record_and_respects_shell_short_circuit(trial, side):
    setattr(trial, side + "_exit", 7)
    row = gate_records.run("G-RNG", trial.invoke, identity=trial.identity)
    assert row["passed"] is False and row["exit_code"] == 7
    assert len(row["segments"]) == (1 if side == "remote" else 2)
    assert any(step[0] == "local" for step in trial.calls) == (side == "local")
    assert records.records(gates.gate_log()) == [row]


@pytest.mark.parametrize("field,bad", [
    ("code_rev", _sha("another")), ("inventory_sha256", _sha("other")), ("image_sha256", _sha("other")),
    ("gate", "G-ARNES"), ("stdout_sha256", _sha("shortened")), ("command_sha256", _sha("other")),
    ("receipt_sha256", "z" * 64), ("exit_code", False), ("exit_code", 1), ("worker_id", "private"),
])
def test_mixed_identity_or_unverified_proof_never_publishes(trial, field, bad):
    def invoke(*args):
        rc, output, proof = trial.invoke(*args)
        proof[field] = bad
        return rc, output, proof
    with pytest.raises(ValueError, match="proof"):
        gate_records.run("G-RNG", invoke, identity=trial.identity)
    assert not records.records(gates.gate_log())
    assert not any(step[0] == "local" for step in trial.calls)


@pytest.mark.parametrize("defect", ["short", "missing", "exit", "binary", "normalized", "truncated"])
def test_incomplete_or_rewritten_response_is_not_a_test_failure(trial, defect):
    def invoke(*args):
        rc, output, proof = trial.invoke(*args)
        if defect == "short":
            return rc, output
        if defect == "missing":
            del proof["receipt_sha256"]
        if defect == "exit":
            rc = False
        if defect == "binary":
            output = output.encode()
        if defect == "normalized":
            output = output.replace("\r\n", "\n")
        if defect == "truncated":
            output = output[:-1]
        return rc, output, proof
    with pytest.raises(ValueError):
        gate_records.run("G-RNG", invoke, identity=trial.identity)
    assert not records.records(gates.gate_log())
    assert not any(step[0] == "local" for step in trial.calls)


@pytest.mark.parametrize("after_remote", [False, True])
def test_resource_denial_blocks_next_segment(trial, monkeypatch, after_remote):
    def guard():
        if trial.calls or not after_remote:
            raise RuntimeError("unavailable")

    monkeypatch.setattr(runtime, "preflight", guard)
    with pytest.raises(RuntimeError, match="unavailable"):
        gate_records.run("G-ARNES", trial.invoke, identity=trial.identity)
    assert [step[0] for step in trial.calls] == (["remote"] if after_remote else [])
    assert not records.records(gates.gate_log())


@pytest.mark.parametrize("when", ["before", "after_remote", "after_local", "identity", "plan", "registry", "arms"])
def test_rechecks_code_identity_and_plan(trial, monkeypatch, when):
    original = gates.gate_log()
    if when == "before":
        (trial.root / "MD/test.py").write_text("value = 2")

    def invoke(*args):
        response = trial.invoke(*args)
        if when == "after_remote":
            (trial.root / "DWM/test.py").write_text("value = 2")
        if when == "identity":
            trial.identity["inventory_sha256"] = _sha("mutated")
        if when == "plan":
            trial.plan.write_text("changed")
        if when == "registry":
            monkeypatch.setenv("DWM_REG", str(trial.root / "alternate"))
        if when == "arms":
            monkeypatch.setenv("DWM_ARMS", "A")
        return response

    def local(*args, **kw):
        response = trial.execute(*args, **kw)
        if when == "after_local":
            (trial.root / "MD/test.py").write_text("value = 2")
        return response

    monkeypatch.setattr(subprocess, "run", local)
    with pytest.raises(ValueError):
        gate_records.run("G-RNG", invoke, identity=trial.identity)
    assert not records.records(original)
    assert any(step[0] == "remote" for step in trial.calls) == (when != "before")
    assert any(step[0] == "local" for step in trial.calls) == (when == "after_local")


def test_bad_identity_command_or_gate_never_launches(trial):
    cmd = trial.catalog["G-RNG"]
    for bad in (None, cmd + " && true", cmd + "; echo", cmd.replace("$DWM", "$MD"),
                cmd.replace(" -m pytest", " -m other"), trial.catalog["G-SOMBRA"]):
        with pytest.raises(ValueError):
            gate_records.segment(bad)
    for name in set(trial.catalog) - set(_SPLIT):
        with pytest.raises(ValueError, match="split gate"):
            gate_records.run(name, trial.invoke, identity=trial.identity)
    for identity in ({}, dict(trial.identity, host="private"), dict(trial.identity, image_sha256="A" * 64)):
        with pytest.raises(ValueError, match="identity"):
            gate_records.run("G-RNG", trial.invoke, identity=identity)
    assert not trial.calls and not records.records(gates.gate_log())
