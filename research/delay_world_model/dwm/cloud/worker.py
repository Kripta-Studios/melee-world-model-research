"""Narrow F0 job dispatcher. No shell text, arbitrary paths or models in requests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback

from dwm.cloud import gate_records, runtime as rt
from dwm.registry import access, gates, runtime
from dwm.registry.records import append, canonical, file_sha, publication, records, sha, utc

ARMS = "A,A0,E-full,E-matched,Ea,Es,Xp,Xz,N2"
STARTUP = ('cd $DWM && DWM_ARMS=' + ARMS + ' $PY -m pytest -q -s --no-header tests/test_arm_startup.py'
           ' && $PY -m pytest -q -s --no-header tests/test_profile_remote.py')


def _command(job):
    if job in rt.GATES:
        return gate_records.segment(gates.commands()[job])[0]
    if job == "startup":
        return STARTUP
    raise ValueError("not a test job")


def _test(job, out, *, collect=False):
    command = _command(job)
    if collect:
        command = command.replace(" -m pytest ", " -m pytest --collect-only ")
    log = out / (job + ".log" if collect else "stdout.log")
    with log.open("xb") as dst:
        proc = subprocess.run(["bash", "-euo", "pipefail", "-c", command], cwd=os.environ["DWM"],
                              stdout=dst, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    print("test", job, proc.returncode, log.stat().st_size, flush=True)
    return dict(command_sha256=hashlib.sha256(command.encode()).hexdigest(),
                stdout_sha256=file_sha(log), exit_code=proc.returncode)


def _imports(root):
    import numpy
    import scipy
    import torch
    import transformers
    import onnxruntime
    import melee
    import melee_sim
    from dwm.data.leak import authority, e1_module
    from dwm.farm import campaign, launch, observation, measurement, reference, telemetry, supervisor
    from dwm.registry import rivals
    from farm import run, phillip, replay_pair, present, present_adapter, checkpoint_es, shadow
    from melee_llm.bots import bot_faynt, bot_phillip, server
    from melee_llm.bench import entrants
    from slippi_db import parse_libmelee
    from slippi_ai import eval_lib, onnx_policies
    from dwm.fixtures import replay_source, load_fixture, traj_hash

    for module in (numpy, scipy, transformers, onnxruntime, melee, parse_libmelee, eval_lib, onnx_policies):
        if not Path(module.__file__).resolve().is_relative_to(root / "deps"):
            raise ValueError("unexpected distribution " + module.__name__)
    for module in (campaign, run, server, melee_sim, authority(), e1_module("adapter_faynt")):
        if not Path(module.__file__).resolve().is_relative_to(root / "farm"):
            raise ValueError("unexpected local import " + module.__name__)
    for name in ("melee-llm-base", "melee-llm-dwm"):
        replay_source(root / "farm" / name)
    rivals.checked_paths()
    if len(present_adapter.ea_actions()) != 179:
        raise ValueError("unapproved Ea action vocabulary")
    if traj_hash(load_fixture("trace_v1")) != rt.TRACE:
        raise ValueError("unapproved fixture")
    inventory = campaign.Inventory()
    for edition, digest in rt.MODEL_HASH.items():
        if inventory.native("10M-" + edition)[1] != digest:
            raise ValueError("unexpected model inventory")
    for edition in ("Faynt-10M-Arena", "Faynt-10M-Base"):
        folder = root / "farm/melee-llm/vendor/Faynt-Tournament/weights" / edition
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cfg = AutoConfig.from_pretrained(str(folder), trust_remote_code=True, local_files_only=True)
        for key in ("AutoModel", "AutoModelForCausalLM"):
            if key in cfg.auto_map:
                get_class_from_dynamic_module(cfg.auto_map[key], str(folder), local_files_only=True)
    return dict(python=sys.version.split()[0], torch=str(torch.__version__), numpy=numpy.__version__,
                scipy=scipy.__version__, onnxruntime=onnxruntime.__version__, transformers=transformers.__version__)


def _parser_checks(root, out):
    """Run the four CPU tests with lazy imports against the extracted projection."""
    expression = ("obs_ring_delivers_copies or finished_lane_does_not_reappear or "
                  "cursor_wrap_1024_keeps_history or adapter_gamestate_row_roundtrip")
    log = out / "parser.log"
    with log.open("xb") as dst:
        subprocess.run([sys.executable, "-B", "-m", "pytest", "-q",
                        "train/tests/test_present_parity.py", "-k", expression],
                       cwd=root / "farm/melee-llm-dwm", stdin=subprocess.DEVNULL,
                       stdout=dst, stderr=subprocess.STDOUT, check=True)
    text = log.read_text(encoding="utf-8")
    if (not re.search(r"^4 passed\b", text, re.M)
            or re.search(r"\b[1-9]\d* (failed|skipped|errors?|xfailed|xpassed)\b", text)):
        raise ValueError("incomplete CPU parser coverage")
    return file_sha(log)


def _diagnostic(root, doc, out):
    if os.environ.get("DWM_CLOUD_WORKER") or os.environ["CUDA_VISIBLE_DEVICES"] != "" or root == rt.ROOT:
        raise ValueError("invalid CPU diagnostic")
    subprocess.run(["bash", "scripts/check_env.sh"], check=True)
    installed = _imports(root)
    from dwm.cloud import replay
    checkouts = replay.check_cpu(root)
    parser_sha = _parser_checks(root, out)
    from dwm.farm import campaign
    rev = rt.physical(doc, rt.environment())
    inventory = campaign.Inventory()
    for exp in rt.SCOPE[:2]:
        contract = campaign.construct(exp, {}, inventory, rev)
        campaign.check_resources(contract, record=False)
        print(exp, "dry construction", len(contract["cells"]), sha(contract))
    for job in (*rt.GATES, "startup"):
        if _test(job, out, collect=True)["exit_code"]:
            raise ValueError("cannot collect " + job)
    trace = rt.verify_trace()
    print("verified isolated trace", trace, flush=True)
    subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-s", "tests/test_profile_remote.py"],
                   check=True)
    return dict(installed=installed, tests="collect-only", trace_sha256=trace, plat_fixture=True,
                cpu_arena=checkouts, cpu_parser_sha256=parser_sha)


def _platform():
    import torch
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090"):
        raise ValueError("one approved 4090 is required")
    info = torch.cuda.get_device_properties(0)
    if info.total_memory < 22 * 2**30:
        raise ValueError("insufficient device memory")
    return dict(name=info.name, total_bytes=info.total_memory, capability=list(torch.cuda.get_device_capability()),
                torch=str(torch.__version__), cuda=str(torch.version.cuda))


def _bootstrap(root, doc):
    from dwm.farm import campaign
    from dwm.cloud import resources
    record = dict(installed=_imports(root), gpu=_platform(), physical=campaign.revisions(),
                  available=list(resources.available()))
    if record["physical"] != rt.physical(doc, rt.environment()):
        raise ValueError("projection disagrees with source")
    record["trace_sha256"] = rt.verify_trace()
    publication(root / "trace.sha256", record["trace_sha256"].encode())
    return record


def _heartbeat(out, job, stop, active):
    start = time.monotonic()
    while not stop.is_set():
        data = dict(stage=job, elapsed_s=time.monotonic() - start)
        if job != "cell":
            data["pid"] = os.getpid()
        if active:
            from dwm.farm import monitor
            path = active[0]
            try:
                data.update(pid=int((path / "worker.pid").read_text()), rows=monitor._rows(path))
            except (OSError, ValueError):
                pass
        try:
            temp = out / "pending.json"
            temp.write_bytes(canonical(data))
            os.replace(temp, out / "status.json")
        except OSError:
            traceback.print_exc()
            return
        stop.wait(3)


def _install(payload, doc):
    from dwm.eval import prereg
    from dwm.farm import campaign, integrity, supervisor
    if set(payload) != {"exp", "manifest", "inventory_sha256", "gates", "contracts", "profile"}:
        raise ValueError("unexpected cell payload")
    exp = payload["exp"]
    if exp not in rt.SCOPE:
        raise ValueError("undeclared experiment")
    required = {exp} | ({"F0a"} if exp == "F0b" else set())
    if set(payload["contracts"]) != required:
        raise ValueError("unexpected parent bundle")
    for parent, bundle in payload["contracts"].items():
        if set(bundle) != set(rt.CHECKS):
            raise ValueError("wrong contract bundle")
        dest = integrity.experiment(parent)
        for name in rt.CHECKS:
            path = dest / name
            data = bundle[name].encode()
            if path.is_symlink() or path.exists() and path.read_bytes() != data:
                raise ValueError("worker contract conflict")
            if not path.exists():
                publication(path, data)
    approvals = payload["gates"]
    if [r["gate"] for r in approvals] != list(gates.required(exp)):
        raise ValueError("wrong worker gate set")
    known = records(gates.gate_log())
    for row in approvals:
        if (set(row) != {"gate", "command", "code_rev", "passed", "evidence_sha256"}
                or row["passed"] is not True or row["command"] != gates.commands()[row["gate"]]
                or row["gate"] not in gates.HIST and row["code_rev"] != doc["source"]["code_rev"]
                or not re.fullmatch("[0-9a-f]{64}", row["evidence_sha256"])):
            raise ValueError("invalid gate evidence")
        if row not in known:
            append(gates.gate_log(), row)
    contract = campaign.load_contract(exp)
    gates.check(exp)
    prereg.verify(exp)
    campaign.check_resources(contract, record=False, revalidate=True)
    template = payload["manifest"]
    key, attempt = template["cell_id"], template["attempt_id"]
    cell = contract["cells"][key]
    if (type(attempt) is not int or attempt not in (1, 2) or template["jobs"] != 1
            or canonical(template["cell"]) != canonical(cell) or integrity.cell_id(cell) != key):
        raise ValueError("unregistered cell or attempt")
    for field in ("exec_mode", "code_rev", "adapter_rev", "data_sha", "rival_sha", "rng", "sim_rev", "module_sha"):
        if template[field] != cell[field]:
            raise ValueError("inconsistent attempt")
    return contract, key, attempt


def _cell(payload, doc, out, active):
    from dwm.farm import supervisor as sup, thermal, monitor
    from dwm.farm.integrity import safe_run_path
    contract, key, attempt = _install(payload, doc)
    cell = contract["cells"][key]
    root = sup.run_root(payload["exp"])
    root.mkdir(exist_ok=True)
    path = sup.attempt_path(root, key, attempt)
    if path.exists():
        raise ValueError("remote attempt already exists")
    path.parent.mkdir(exist_ok=True)
    with sup.locked(root / "supervisor.lock"), sup.locked(path.parent / "cell.lock"):
        sup.immutable(root / "manifest.json", canonical(dict(contract=contract, sha256=sha(contract), jobs=1)))

        def running():
            if time.monotonic() - started > 240 or time.time() + 300 > int(os.environ["DWM_JOB_DEADLINE"]):
                raise RuntimeError("no admissible thermal window within preflight reserve")
            monitor.assert_launchable(root)

        started = time.monotonic()
        before = thermal.before_launch(running)
        runtime.preflight(1, owned_root=root)
        info = dict(nvidia_smi=sup.gpu_summary(), python=sys.version.split()[0], jobs=1, workers=1)
        if "4090" not in info["nvidia_smi"]:
            raise ValueError("device changed")
        manifest = dict(payload["manifest"], host=socket.gethostname(), utc=utc(), env_info=info)
        active.append(path)
        sup.write_state(root, "running")
        try:
            code = sup.execute(path, cell, attempt, manifest=manifest)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            if not (path / "worker.pid").is_file():
                raise
            traceback.print_exc()
            code = -1
        finally:
            sup.write_state(root, "interrupted")
        readings = thermal.after_exit(before)
        thermal.validate(readings)
        sup.save_thermal(path, code, readings)
        if sup.stored_thermal(path) != (code, readings):
            raise ValueError("inconsistent thermal archive")
        dst = out / "attempt"
        dst.mkdir()
        for name, digest in sup.fingerprint(path).items():
            src = safe_run_path(path / name)
            if name == "worker.exit" or not src.is_file() or src.stat().st_nlink != 1:
                raise ValueError("unexpected worker artifact")
            shutil.copyfile(src, dst / name)
            if file_sha(dst / name) != digest:
                raise ValueError("output changed during transfer")
        history = monitor._history(root)
        publication(out / "alerts.json", canonical(history))
        response = dict(exit_code=code, alert=bool(history and history[-1]["event"] == "ALERT"))
        publication(out / "response.json", canonical(response))
        return dict(response_sha256=sha(response), artifacts_sha256=sha(sup.fingerprint(path)),
                    exit_code=0 if code == 0 else 1, worker_exit=code)


def _profile(payload):
    if payload["exp"] in rt.SCOPE[:2]:
        if payload["profile"] is not None:
            raise ValueError("unexpected capacity before measurement")
        return
    if payload["exp"] not in rt.SCOPE or set(payload["profile"]) != {"profile.json", "profile.sha256"}:
        raise ValueError("missing physical profile")
    directory = Path(os.environ["DWM_EXP"]) / "F0-profile"
    if directory.is_symlink():
        raise ValueError("invalid profile location")
    for name in ("profile.json", "profile.sha256"):
        data = payload["profile"][name].encode()
        path = directory / name
        if path.is_symlink() or path.exists() and path.read_bytes() != data:
            raise ValueError("worker profile conflict")
        if not path.exists():
            publication(path, data)
    os.environ["DWM_VERIFIED_PROFILE_SHA"] = file_sha(directory / "profile.json")


def _refusal(payload, active, exc):
    """Only before the irreversible boundary. Absence of output alone is insufficient."""
    from dwm.farm import supervisor
    if active or payload["exp"] not in rt.SCOPE:
        raise exc
    row = payload["manifest"]
    path = supervisor.attempt_path(supervisor.run_root(payload["exp"]), row["cell_id"], row["attempt_id"])
    if path.exists() or path.is_symlink():
        raise exc
    return dict(exit_code=75, before_launch=True, exception=type(exc).__name__,
                request_sha256=sha(payload), cell_id=row["cell_id"], attempt_id=row["attempt_id"])


def _dispatch(root, doc, job, payload, out, active):
    if job != "cell" and set(payload) != {"inventory_sha256"}:
        raise ValueError("test accepts no overrides")
    if job == "diagnostic":
        return _diagnostic(root, doc, out)
    if job == "cell":
        _profile(payload)
    runtime.preflight(1)
    if rt.worker() != doc:
        raise ValueError("unexpected execution identity")
    if job == "bootstrap":
        return _bootstrap(root, doc)
    if (root / "trace.sha256").read_text() != rt.TRACE:
        raise ValueError("missing portable verification")
    if job in rt.GATES or job == "startup":
        return _test(job, out)
    if job == "cell":
        return _cell(payload, doc, out, active)
    if job == "preflight":
        from dwm.cloud import resources
        from dwm.farm import thermal
        return dict(available=list(resources.available()), gpu=_platform(), temperature=thermal.sample())
    raise ValueError("job outside F0")


def run(root, job, payload, out):
    doc = rt.read_inventory(root / "inventory.json", payload["inventory_sha256"])
    stop, active = threading.Event(), []
    thread = threading.Thread(target=_heartbeat, args=(out, job, stop, active), daemon=True)
    thread.start()
    start = time.monotonic()
    try:
        rt.verify_files(root, doc)
        previous = records(access.access_log())
        try:
            result = _dispatch(root, doc, job, payload, out, active)
        except Exception as exc:
            if job != "cell":
                raise
            traceback.print_exc()
            result = _refusal(payload, active, exc)
        finally:
            reads = records(access.access_log())
            if reads[:len(previous)] != previous or any(r["event"] != "read" for r in reads):
                raise ValueError("worker access history changed")
            publication(out / "reads.json", canonical(reads[len(previous):]))
        rt.verify_files(root, doc)
        record = dict(job=job, payload_sha256=sha(payload), inventory_sha256=sha(doc),
                      image_sha256=doc["image_sha256"], worker_rev=doc["worker_rev"],
                      code_rev=doc["source"]["code_rev"], env=rt.environment(),
                      elapsed_s=time.monotonic()-start, result=result)
        publication(out / "result.json", canonical(record))
        return result.get("exit_code", 0)
    finally:
        stop.set()
        thread.join()
