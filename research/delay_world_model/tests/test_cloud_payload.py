"""F0 projection, replica and receipt tests. No provider, models or GPU."""
from types import SimpleNamespace

import pytest

from dwm.cloud import controller as ctl, endpoint, pack, runtime as rt, worker
from dwm.registry import access, gates, records


@pytest.fixture
def doc():
    source = dict(code_rev="a"*64, sim_rev=rt.SIM, adapter_rev=rt.ADAPTER,
                  sim_binary_sha=rt.SOURCE, data_sha=rt.DATA, env="Linux x86_64 Python 3.12.3")
    paths = {"farm/melee-brute/" + rt.LIB: rt.BINARY, "farm/dwm-code/dwm/a.py": "b"*64,
             "farm/melee-llm-dwm/train/a.py": "d"*64}
    files = {path: dict(size=1, sha256=v) for path, v in paths.items()}
    return dict(schema="dwm/cloud-runtime/1", source=source, image_sha256=rt.IMAGE,
                worker_rev=rt.projected(files), files=files)


@pytest.mark.parametrize("name", ["../early.npz", "farm/.hidden", "/outside.py", ".env",
                                  "farm/user.json", "data/secrets.json", "farm/metadata/secrets/x.py",
                                  "farm/disc.ISO", "farm/tmp/data.slp", "farm/p.key", "farm/val_b/rows.npy",
                                  "farm/id_ed25519", "farm/test_retired/private.json", "farm/x\\tmp.bin"])
def test_block_ineligible_names_before_access(name):
    with pytest.raises(ValueError):
        pack._check_path(name)


@pytest.mark.parametrize("ext", [".so", ".onnx", ".mp4", ".py", ".txt"])
def test_private_content(ext):
    pack._safe_content("data" + ext, b"both branch conditions, bad hf_not-a-token")
    with pytest.raises(ValueError):
        pack._safe_content("data" + ext, b"B" * 150 + b"C:\\Users\\someone\\file")
    with pytest.raises(ValueError):
        pack._safe_content("data" + ext, b"hf_" + b"!"*35 + b"hf_" + b"1"*40)


def test_pinned_files_are_not_overwritten_or_linked(tmp_path):
    p = tmp_path / "source.py"
    p.write_bytes(b"abc")
    files = {}
    pack._put(files, "farm/a.py", p, records.file_sha(p))
    with pytest.raises(ValueError):
        pack._put(files, "farm/a.py", p)
    with pytest.raises(ValueError):
        pack._put(files, "farm/b.py", p, "1"*64)
    link = tmp_path / "link"
    link.symlink_to(p)
    with pytest.raises(ValueError):
        pack._put(files, "farm/b.py", link)


def test_full_source_and_worker_are_distinct(tmp_path, doc):
    raw = records.canonical(doc)
    inventory = tmp_path / "inventory.json"
    inventory.write_bytes(raw)
    found = rt.read_inventory(inventory, records.sha(doc))
    rev = rt.physical(found, "Linux x86_64 Python 3.12.7")
    assert rev["code_rev"] == doc["source"]["code_rev"] != rev["worker_rev"]
    assert rev["sim_binary_sha"] == rt.BINARY and rev["sim_binary_source_sha"] == rt.SOURCE
    assert rev["env"].endswith("3.12.7") and rev["inventory_sha256"] == records.sha(doc)
    inventory.write_bytes(raw + b" ")
    with pytest.raises(ValueError):
        rt.read_inventory(inventory, records.file_sha(inventory))


@pytest.mark.parametrize("alter", ["source", "sim", "worker", "data", "image", "path", "platform"])
def test_worker_identity_drift_fails(doc, alter):
    env = "Linux x86_64 Python 3.12.7"
    if alter == "source":
        doc["source"]["sim_binary_sha"] = rt.BINARY
    elif alter == "sim":
        doc["files"]["farm/melee-brute/" + rt.LIB]["sha256"] = rt.SOURCE
    elif alter == "worker":
        doc["files"]["farm/dwm-code/dwm/a.py"]["sha256"] = "e"*64
    elif alter == "data":
        doc["source"]["data_sha"] = "e"*64
    elif alter == "image":
        doc["image_sha256"] = "a"*64
    elif alter == "path":
        doc["files"]["deps/../file"] = dict(sha256="b"*64, size=1)
    else:
        env = "Linux x86_64 Python 3.13.1"
    with pytest.raises(ValueError):
        rt.physical(doc, env)


def test_controller_keeps_local_revision_authority(isolated, monkeypatch, doc):
    folder = isolated["G"] / "dwm-data/technical/tests"
    folder.mkdir(parents=True)
    records.publication(folder / "inventory.json", records.canonical(doc))
    s = dict(inventory_sha256=records.sha(doc), trace_sha256=rt.TRACE, env=doc["source"]["env"])
    records.publication(folder / "placement.json", records.canonical(s))
    monkeypatch.setenv("DWM_CLOUD_CONTEXT", str(folder / "placement.json"))
    monkeypatch.setenv("DWM_PLACEMENT_SHA", records.sha(s))
    with pytest.raises(access.AccessDenied):
        rt.local_revisions(doc["source"])
    records.append(access.access_log(), {"stop":"STOP-3", "event":"open"})
    assert rt.local_revisions(doc["source"]) == rt.physical(doc, s["env"])
    with pytest.raises(ValueError):
        rt.local_revisions(dict(doc["source"], code_rev="c"*64))


def test_false_worker_never_maps_a_gate(isolated, monkeypatch):
    monkeypatch.setenv("DWM_CLOUD_WORKER", "session")
    monkeypatch.setenv("DWM_RUNTIME_SHA", "b"*64)
    with pytest.raises(ValueError, match="physical"):
        rt.worker()


def test_literal_commands_have_no_payload_overrides(monkeypatch, doc, tmp_path):
    for gate in rt.GATES:
        assert worker._command(gate) + " && cd $DWM" in gates.commands()[gate]
        with pytest.raises(ValueError, match="no overrides"):
            worker._dispatch(tmp_path, doc, gate, {"override": "bogus"}, tmp_path, [])
    with pytest.raises(ValueError):
        worker._command("G-HIST-FARM")


def test_retrieve_receipt_rehashes_every_byte(tmp_path, doc):
    payload = dict(inventory_sha256=records.sha(doc))
    f = tmp_path / "stdout.log"
    f.write_bytes(b"raw\r\n")
    receipt = dict(job="G-RNG", lease="synthetic", payload_sha256=records.sha(payload),
                   files=endpoint.collect(tmp_path), exit=0)
    assert ctl._check_receipt(receipt, payload, "G-RNG", tmp_path, "synthetic") == records.sha(receipt)
    f.write_bytes(b"raw\n")
    with pytest.raises(ValueError):
        ctl._check_receipt(receipt, payload, "G-RNG", tmp_path, "synthetic")


def test_verified_response_bound_to_runtime(tmp_path, doc):
    payload = dict(inventory_sha256=records.sha(doc))
    receipt = dict(job="bootstrap", payload_sha256=records.sha(payload), exit=0)
    record = dict(receipt, code_rev=doc["source"]["code_rev"], inventory_sha256=records.sha(doc),
                  image_sha256=rt.IMAGE, worker_rev=doc["worker_rev"], result={})
    ctl._check_result(record, receipt, doc, payload)
    for key in ("inventory_sha256", "image_sha256", "payload_sha256", "code_rev", "worker_rev", "job"):
        with pytest.raises(ValueError):
            ctl._check_result(dict(record, **{key: "x"}), receipt, doc, payload)
    with pytest.raises(ValueError):
        ctl._check_result(record, dict(receipt, exit=1), doc, payload)


def test_access_evidence_only_declared_ranges(tmp_path, isolated):
    records.append(access.registry() / "task_log.jsonl", dict(task="T-F0-07", estado="DONE"))
    f = tmp_path / "reads.json"
    row = dict(event="read", utc=records.utc(), phase="T-F0-12", resource="F0-smoke", seed0=20008, games=8)
    f.write_bytes(records.canonical([row]))
    assert ctl._record_reads(tmp_path, "a"*64) == 1
    assert records.records(access.access_log()) == [dict(row, receipt_sha256="a"*64, origin="RunPod")]
    for illegal in (dict(event="open"), dict(resource="val_b"), dict(seed0=20009), dict(phase="F6-C")):
        f.write_bytes(records.canonical([row, dict(row, **illegal)]))
        with pytest.raises((ValueError, access.AccessDenied)):
            ctl._record_reads(tmp_path, "b"*64)
    assert len(records.records(access.access_log())) == 1


def test_no_calibration_before_profile(isolated):
    for exp in (*rt.SCOPE[2:], "F3a", "F0", "F1"):
        with pytest.raises(ValueError):
            ctl._cell_scope(exp)


def test_insufficient_window_never_posts(isolated, monkeypatch, doc, tmp_path):
    records.append(access.access_log(), dict(stop="STOP-3", event="open"))
    monkeypatch.setattr(ctl, "authority", lambda: None)
    monkeypatch.setattr(ctl.runtime, "preflight", lambda n: None)
    monkeypatch.setattr(ctl, "code_revision", lambda: doc["source"]["code_rev"])
    owner = ctl.Owner(SimpleNamespace(remaining_s=15), tmp_path, doc, tmp_path)
    with pytest.raises(ctl.bridge.NotDispatched):
        owner.send("cell", exp="F0-profile")
    assert not list(tmp_path.glob("*.request.json")) and owner.index == 0


def test_startup_requires_nine_arms_and_plat(tmp_path):
    lines = [records.canonical(dict(kind="technical_prefix", arm=a, lanes=8, design_D=0 if a == "A0" else 12,
                                    hashes={"MB":rt.BINARY}, seeds=list(range(20008, 20016)))) for a in ctl.ARMS]
    lines += [b"9 passed in 1.32s", b"plat transport, fixture only 48 active seat frames 1890", b"1 passed in 3.40s"]
    path = tmp_path / "stdout.log"

    def read(data):
        path.write_bytes(b"\n".join(data))
        return ctl._startup(tmp_path, dict(exit_code=0, stdout_sha256=records.file_sha(path)))

    assert [r["arm"] for r in read(lines)] == ctl.ARMS
    for altered in (lines[1:], lines[:-1], lines + [b"1 skipped"], [*lines[:-2],lines[-1]]):
        with pytest.raises(ValueError):
            read(altered)


def test_scoped_environment_restores_on_error(monkeypatch):
    import os
    monkeypatch.delenv("DWM_CLOUD_QUEUE", raising=False)
    with pytest.raises(ArithmeticError):
        with ctl._environment(DWM_CLOUD_QUEUE="x"):
            assert os.environ["DWM_CLOUD_QUEUE"] == "x"
            with pytest.raises(ValueError):
                with ctl._environment(DWM_CLOUD_QUEUE="y"):
                    pytest.fail("overlapping lease")
            raise ArithmeticError
    assert "DWM_CLOUD_QUEUE" not in os.environ


def test_gate_receipt_cannot_certify_other_worker(isolated, monkeypatch, doc):
    monkeypatch.setattr(gates, "commands", lambda: {g:g + " literal" for g in gates.PROFILE})
    monkeypatch.setattr(gates, "check", lambda exp: None)
    for gate in gates.PROFILE:
        row = dict(gate=gate, command=gate + " literal", passed=True,
                   code_rev=doc["source"]["code_rev"], identity={"inventory_sha256":records.sha(doc)})
        records.append(gates.gate_log(), row)
    proof = ctl._gates("F0-profile", doc)
    assert [r["gate"] for r in proof] == list(gates.PROFILE)
    assert all(r["passed"] and len(r["evidence_sha256"]) == 64 for r in proof)
    other = dict(doc, worker_rev="c"*64)
    with pytest.raises(ValueError):
        ctl._gates("F0-profile", other)


def test_ea_reads_only_hash_bound_statistics(tmp_path, isolated, monkeypatch):
    from dwm.eval import probes
    path = access.registry() / "baselines/rfox_train_stats.json"
    records.publication(path, b'{"vocab":{"actions":[]}}')
    item = dict(event="read", resource="train", phase="F0", utc=records.utc())
    records.publication(tmp_path / "reads.json", records.canonical([item]))
    with pytest.raises(ValueError):
        ctl._record_reads(tmp_path, "e"*64)
    monkeypatch.setattr(probes, "RFOX_SHA", records.file_sha(path))
    assert ctl._record_reads(tmp_path, "e"*64) == 1
    assert records.records(access.access_log()) == [dict(item, origin="RunPod", receipt_sha256="e"*64)]


def test_refusal_proves_no_worker_and_binds_attempt(isolated, tmp_path):
    payload = dict(exp="F0-profile", manifest=dict(cell_id="1" * 64, attempt_id=1))
    refusal = worker._refusal(payload, [], ValueError("unavailable"))
    assert refusal["exit_code"] == 75
    with pytest.raises(ctl.bridge.NotDispatched):
        ctl._cell_result(tmp_path, refusal, payload, "e"*64)
    with pytest.raises(ValueError):
        ctl._cell_result(tmp_path, dict(refusal, request_sha256="b"*64), payload, "e"*64)
    with pytest.raises(ValueError):
        ctl._cell_result(tmp_path, dict(refusal, attempt_id=2), payload, "e"*64)
    with pytest.raises(OSError):
        worker._refusal(payload, [object()], OSError("crossed launch boundary"))
    path = isolated["DWM_RUNS"] / "F0-profile" / ("1"*64) / "attempt-1"
    path.mkdir(parents=True)
    with pytest.raises(OSError):
        worker._refusal(payload, [], OSError("existing"))
    (tmp_path / "attempt").mkdir()
    with pytest.raises(ValueError, match="ambiguous"):
        ctl._cell_result(tmp_path, refusal, payload, "e"*64)


@pytest.mark.parametrize("exit_code", [0, -9, 1, 125])
def test_receipt_reflects_physical_worker_failure(tmp_path, exit_code):
    response = dict(exit_code=exit_code, alert=False)
    records.publication(tmp_path / "response.json", records.canonical(response))
    f = tmp_path / "attempt/worker.pid"
    records.publication(f, b"35\n")
    result = dict(exit_code=int(exit_code!=0), worker_exit=exit_code, response_sha256=records.sha(response),
                  artifacts_sha256=records.sha({f.name:records.file_sha(f)}))
    assert ctl._cell_result(tmp_path, result, {}, "a"*64) == response
    with pytest.raises(ValueError, match="physical"):
        ctl._cell_result(tmp_path, dict(result, exit_code=int(exit_code==0)), {}, "a"*64)
    f.write_bytes(b"36\n")
    with pytest.raises(ValueError, match="fingerprints"):
        ctl._cell_result(tmp_path, result, {}, "a"*64)


def test_remote_profile_budget_is_sealed_and_uses_measured_peak(isolated, monkeypatch):
    from dwm.cloud import resources
    monkeypatch.setenv("DWM_VERIFIED_PROFILE_SHA", "")
    folder = isolated["DWM_EXP"] / "F0-profile"
    assert resources._budget(folder) == 5 * 2**30
    rss = 4 * 2**30
    doc = dict(schema="dwm-profile/1", max_rss_bytes=rss, jobs=1, games=336, smoke={"games":8},
               cells=[dict(n=48, resources=dict(rss_budget_bytes=rss)) for _ in range(7)],
               memory_budget_bytes=rss + 2 * 2**30, reserve_bytes=2 * 2**30)
    fixture = {"profile.json":records.canonical(doc).decode(), "profile.sha256":records.sha(doc)+"  profile.json\n"}
    with pytest.raises(ValueError):
        worker._profile(dict(exp="F0-smoke", profile=fixture))
    worker._profile(dict(exp="F0a", profile=fixture))
    assert resources._budget(folder) == 6 * 2**30
    (folder / "profile.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed"):
        resources._budget(folder)
    with pytest.raises(ValueError, match="conflict"):
        worker._profile(dict(exp="F0b", profile=fixture))


def test_sealed_local_cell_to_worker_and_back_on_two_fresh_roots(
        isolated, doc, monkeypatch, tmp_path, fake_results):
    """Keep actual gate, contract, design, publication, monitor and receipt validators."""
    from pathlib import Path
    from conftest import ToyInventory
    from dwm.eval import prereg
    from dwm.farm import campaign, integrity, monitor, supervisor as sup, thermal

    catalog = integrity.strict_json(
        Path(gates.__file__).with_name("gate_commands.json").read_bytes())
    monkeypatch.setattr(gates, "commands", lambda: catalog)
    exp = "F0-smoke"
    active_rev = rt.physical(doc, doc["source"]["env"])
    monkeypatch.setattr(campaign, "revisions", lambda: active_rev)
    monkeypatch.setattr(campaign, "Inventory", ToyInventory)
    monkeypatch.setattr(gates, "code_revision", lambda: doc["source"]["code_rev"])
    records.append(access.registry() / "task_log.jsonl", dict(task="T-F0-07", estado="DONE"))
    for gate in gates.PROFILE:
        records.append(gates.gate_log(), dict(gate=gate, command=catalog[gate], passed=True,
                       code_rev=doc["source"]["code_rev"], identity={"inventory_sha256":records.sha(doc)}))
    contract = campaign.build(exp)
    prereg.build(exp)
    (key, cell), = contract["cells"].items()
    template = dict(cell=cell, cell_id=key, attempt_id=1, jobs=1, host="TEST-CONTROLLER", utc=records.utc(),
                    env_info={"python":"TEST-META"}, **{k:cell[k] for k in ctl.bridge._MIRRORED})
    body = ctl._cell_request(dict(exp=exp, manifest=template), doc)
    payload = dict(body, inventory_sha256=records.sha(doc))
    encoded = records.canonical(payload)
    endpoint.validate("cell", encoded)
    pack._safe_content("dispatch.json", encoded)
    assert b"TEST-CONTROLLER" not in encoded and b"TEST-META" not in encoded
    assert b"/home/" not in encoded and len(encoded) < 4 * 2**20

    out = isolated["DWM_DATA"] / "technical/receipt"
    queue = isolated["DWM_DATA"] / "technical/queue"
    out.mkdir(parents=True)
    queue.mkdir()
    with monkeypatch.context() as remote:
        base = tmp_path / "session/farm"
        for name, old in isolated.items():
            dest = base / old.relative_to(isolated["G"])
            dest.mkdir(parents=True, exist_ok=True)
            remote.setenv(name, str(dest))
        remote.setenv("DWM_CLOUD_WORKER", "session")
        remote.setenv("DWM_RUNTIME_SHA", records.sha(doc))
        remote.setenv("DWM_JOB_DEADLINE", "4102444800")
        remote.setattr(rt, "worker", lambda: doc)
        remote.setattr(gates, "code_revision", lambda: doc["worker_rev"])
        records.publication(access.registry() / "access_log.jsonl", b"")
        records.publication(access.registry() / "test_gates.jsonl", b"")
        records.append(access.registry() / "task_log.jsonl", dict(task="T-F0-07", estado="DONE"))
        remote.setattr(worker.runtime, "preflight", lambda *args, **kw: None)
        remote.setattr(monitor, "_resource_alarm", lambda: None)
        remote.setattr(sup, "gpu_summary", lambda: "synthetic 4090")
        temp = dict(utc=records.utc(), core_c=46, margin_c=40, sm_mhz=480, power_w=12.3, sw=False,
                    hw=False, sw_us=0, hw_us=0)
        remote.setattr(thermal, "sample", lambda: temp)
        remote.setattr(thermal, "before_launch",
                       lambda guard: dict(samples=[dict(temp, elapsed_s=x) for x in (0.,30.)],
                                          wait_s=30., confirmed=True))

        def execute(path, candidate, attempt, *, manifest):
            assert candidate == cell and manifest["cell_id"] == key and manifest["jobs"] == 1
            assert manifest["host"] != template["host"] and manifest["env_info"]["workers"] == 1
            with monitor.launch_slot(path.parent.parent):
                path.mkdir()
                records.publication(path / "manifest.json", records.canonical(manifest))
                records.publication(path / "worker.pid", b"312\n")
                records.publication(path / "worker.log", b"test")
                return fake_results(path, candidate, attempt)

        remote.setattr(sup, "execute", execute)
        active = []
        result = worker._cell(payload, doc, out, active)
        assert result["worker_exit"] == result["exit_code"] == 0
        assert len(active) == 1 and not (active[0] / "worker.exit").exists()
        with pytest.raises(ValueError, match="already exists"):
            worker._cell(payload, doc, out, [])
    monkeypatch.setenv("DWM_CLOUD_QUEUE", str(queue))
    response = ctl._cell_result(out, result, payload, "a"*64)
    assert response == {"exit_code":0, "alert":False}
    proof = ctl.bridge._receipt(out, queue, dict(exp=exp, manifest=template))
    assert proof["exit_code"] == 0 and proof["files"]["worker.pid"] == records.file_sha(out / "attempt/worker.pid")
    assert records.records(access.access_log()) == []



