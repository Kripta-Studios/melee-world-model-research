"""T-ENV-01, T-SYNC-01 and isolated checks of production scripts."""
import ast
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import pytest

from dwm.registry.records import code_files, sha, tree

DWM = Path(os.environ["DWM"])
MD = Path(os.environ["MD"])
G = Path(os.environ["G"])
REG = Path(os.environ["DWM_REG"])


def _forbidden_import(path):
    if path.suffix == ".py":
        module = ast.parse(path.read_bytes(), filename=str(path))
        for node in ast.walk(module):
            if isinstance(node, ast.Import):
                if any(alias.name.split(".")[0] == "anthropic" for alias in node.names):
                    return True
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "anthropic":
                return True
            if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                func = getattr(node.func, "id", getattr(node.func, "attr", None))
                if func in ("__import__", "import_module") and str(node.args[0].value).split(".")[0] == "anthropic":
                    return True
    if path.suffix in {".js", ".ts", ".cjs", ".mjs", ".tsx", ".jsx"}:
        return bool(re.search(r"""(?:import\s*[(]?|from|require\s*\()\s*["'](?:anthropic|@anthropic-ai/sdk|@ai-sdk/anthropic)(?:/|["'])""",
                              path.read_text(encoding="utf-8")))
    if path.name in {"package.json", "pyproject.toml"} or path.match("requirements*.txt"):
        return bool(re.search(r"(?<![\w-])(?:anthropic|@anthropic-ai/sdk|@ai-sdk/anthropic)(?![\w-])",
                              path.read_text(encoding="utf-8"), re.I))
    return False


def test_no_anthropic_key_or_sdk():
    key_name = "ANTHROPIC_API_KEY"
    if key_name in os.environ:
        pytest.fail(key_name + " presente", pytrace=False)
    check = subprocess.run(["bash", "scripts/check_env.sh"], text=True, capture_output=True)
    assert check.returncode == 0
    assert check.stdout.splitlines() == [key_name + " ausente", "SDK Anthropic ausente"]
    for root in (DWM, MD):
        violations = [str(p.relative_to(root)) for p in code_files(root) if _forbidden_import(p)]
        assert not violations
    # Exercise the presence branch in a process with a synthetic sentinel only.
    fake = dict(os.environ, **{key_name: "DWM-TEST-SENTINEL"})
    denied = subprocess.run(["bash", "scripts/check_env.sh"], env=fake, capture_output=True)
    assert denied.returncode != 0
    assert b"presente" in denied.stderr
    assert b"DWM-TEST-SENTINEL" not in denied.stdout + denied.stderr


@pytest.fixture
def sync_sandbox(tmp_path):
    k = tmp_path / "source with spaces"
    home = tmp_path / "home"
    g = home / "melee-farm"
    m = k / "melee-llm-neutral2-pr"
    source = k / "melee-world-model-research/research/delay_world_model"
    for folder in (g / "melee-llm/vendor", m, source / "scripts", source / "registry", source / "experiments"):
        folder.mkdir(parents=True)
    shutil.copytree(DWM / "dwm", source / "dwm")
    shutil.copytree(DWM / "tools", source / "tools")
    script = source / "scripts/sync_wsl.sh"
    shutil.copyfile(DWM / "scripts/sync_wsl.sh", script)
    (source / "registry/access_log.jsonl").write_text("protected")
    (source / "experiments/contract.json").write_text("protected")
    (m / "original.py").write_text("revision = 0")
    (m / ".env").write_text("sentinel")
    (m / "user.json").write_text("sentinel")
    (m / "data.jsonl").write_text("sentinel")

    def sync(*args, success=True):
        job = subprocess.run(["bash", script, *args], env=dict(os.environ, HOME=str(home)),
                             text=True, capture_output=True)
        assert (job.returncode == 0) == success, job.stderr
        return job
    return g, m, source, sync


def test_sync_excludes_are_anchored(sync_sandbox):
    g, m, src, sync = sync_sandbox
    sync("--snapshot-base")
    assert (g / "dwm-code/dwm/registry/access.py").is_file()
    for name in ("registry", "experiments"):
        assert not (g / "dwm-code" / name).exists()
    for target in ("melee-llm-dwm", "melee-llm-base"):
        for name in (".env", "user.json", "data.jsonl"):
            assert not (g / target / name).exists()
    assert (src / "registry/access_log.jsonl").read_text() == "protected"
    baseline = g / "melee-llm-base"
    fingerprint = (src / "registry/baselines/m_base_tree.json").read_bytes()
    assert json.loads(fingerprint)["sha256"] == sha(tree(baseline))
    assert not (baseline / "original.py").stat().st_mode & 0o222
    assert (g / "melee-llm/vendor").stat().st_mode & 0o200
    (m / "original.py").write_text("revision = 1")
    sync("--snapshot-base")
    assert (baseline / "original.py").read_text() == "revision = 0"
    assert (g / "melee-llm-dwm/original.py").read_text() == "revision = 1"
    assert (src / "registry/baselines/m_base_tree.json").read_bytes() == fingerprint
    assert (DWM / "dwm/registry/access.py").is_file()
    assert not (DWM / "registry").exists() and not (DWM / "experiments").exists()


def test_sync_excludes_quick_check_collision(sync_sandbox):
    """Same bytes count, identical nanosecond mtime, different code in both trees."""
    g, m, src, sync = sync_sandbox
    own = src / "dwm/quick_check.py"
    own.write_text("revision = 0")
    sync("--snapshot-base")
    farm = m / "original.py"
    base = g / "melee-llm-base/original.py"
    for rev in (1, 2):
        for path, target in ((farm, g / "melee-llm-dwm/original.py"),
                             (own, g / "dwm-code/dwm/quick_check.py")):
            path.write_text(f"revision = {rev}")
            stamp = target.stat().st_mtime_ns
            os.utime(path, ns=(stamp, stamp))
            assert path.stat().st_mtime_ns == stamp and path.stat().st_size == target.stat().st_size
            assert path.read_bytes() != target.read_bytes()
        sync()
        assert (g / "melee-llm-dwm/original.py").read_bytes() == farm.read_bytes()
        assert (g / "dwm-code/dwm/quick_check.py").read_bytes() == own.read_bytes()
        assert base.read_text() == "revision = 0"


@pytest.mark.parametrize("target", ["dwm-code", "melee-llm-dwm"])
@pytest.mark.parametrize("hazard", ["symlink", "artifact", "link_inside"])
def test_sync_excludes_preflight_before_either_delete(sync_sandbox, target, hazard):
    g, _, _, sync = sync_sandbox
    sync("--snapshot-base")
    markers = []
    for path in (g / "dwm-code", g / "melee-llm-dwm"):
        marker = path / "untracked.txt"
        marker.write_text("must survive")
        markers.append(marker)
    d = g / target
    if hazard == "symlink":
        moved = g / "foreign"
        d.rename(moved)
        d.symlink_to(moved, target_is_directory=True)
    elif hazard == "artifact":
        (d / "contract.json").write_text("protected")
    else:
        (d / "unknown").symlink_to(g / "melee-llm")
    sync(success=False)
    assert all(f.read_text() == "must survive" for f in markers)


def test_sync_excludes_unverifiable_base(sync_sandbox):
    g, _, src, sync = sync_sandbox
    sync("--snapshot-base")
    (src / "registry/baselines/m_base_tree.json").write_text("{}")
    sync("--snapshot-base", success=False)
    assert (g / "melee-llm-base/original.py").read_text() == "revision = 0"


def test_no_writes_outside_dwm_trees(tmp_path, monkeypatch):
    from farm import common, phillip, rl, run
    protected = (G / "melee-llm", G / "sweep_1812")
    before = {p: p.stat().st_mtime_ns for p in protected if p.exists()}
    assert common.LIVE.resolve() == MD.resolve() == G / "melee-llm-dwm"
    assert phillip.BATCHED.resolve() == G / "dwm-phillip-batched"
    assert rl.run_directory("toy").resolve() == G / "dwm-live/data/train/runs/toy"
    outputs = [Path(os.environ[name]) for name in (
        "DWM_REG", "DWM_EXP", "DWM_RUNS", "DWM_DATA", "DWM_CKPT", "DWM_SIMLOG_DIR", "DWM_RL_RUNS",
        "FARM_PHILLIP_BATCHED")]
    assert all(not path.resolve().is_relative_to(p.resolve()) for path in outputs for p in protected)
    monkeypatch.setenv("DWM_RL_RUNS", str(tmp_path / "runs"))
    directory = rl.run_directory("smoke")
    (directory / "ckpt").mkdir(parents=True)
    (directory / "run.json").write_text(json.dumps({"stage": run.stage_of(0, run.STAGES)}))
    assert json.loads((tmp_path / "runs/smoke/run.json").read_text())["stage"] == "BATTLEFIELD"
    with pytest.raises(ValueError):
        rl.run_directory("../escaped")
    with pytest.raises(ValueError, match="lanes"):
        run.play(None, None, 2, lanes=1, dwm=True)
    with pytest.raises(ValueError, match="worker"):
        run.play_parallel(None, None, 2, lanes=2, workers=2, dwm=True)
    assert before == {p: p.stat().st_mtime_ns for p in protected if p.exists()}


def test_remote_subprocess_imports_dwm_tree(tmp_path, monkeypatch):
    from farm import remote
    (tmp_path / "probe.py").write_text("""
import os
from farm import common
from dwm import contract
class Probe:
    from_events = False
    def __init__(self, *args): pass
    def report(self):
        return common.__file__, str(common.LIVE), contract.__file__, os.environ["PYTHONPATH"]
""")
    monkeypatch.setitem(remote.KINDS, "probe", (sys.executable, tmp_path, "probe:Probe"))
    child = remote.RemoteBrain("probe", "probe:empty", [(0, 1)])
    try:
        path, live, contract, pythonpath = child.report()
    finally:
        child.close()
    assert Path(path) == MD / "train/farm/common.py" and Path(live) == MD
    assert Path(contract) == DWM / "dwm/contract.py"
    historical = os.pathsep.join(map(str, (MD / "train", MD, remote.SIM)))
    assert pythonpath == historical + os.pathsep + os.environ["DWM_EXTRA_PYTHONPATH"]
    monkeypatch.delenv("DWM_EXTRA_PYTHONPATH")
    assert remote.child_environment()["PYTHONPATH"] == historical
    for name in ("MELEE_LLM_LIVE", "FARM_PHILLIP_BATCHED", "DWM_RL_RUNS"):
        monkeypatch.delenv(name)
    subprocess.run([sys.executable, "-c", """
from farm import common, phillip, rl
from pathlib import Path
assert common.LIVE == Path.home() / "projects/ai/melee-llm"
assert rl.run_directory("x") == common.LIVE / "data/train/runs/x"
assert phillip.BATCHED == Path("/mnt/data/melee/phillip-batched")
"""], cwd=tmp_path, env=remote.child_environment(), check=True)


def test_phillip_conversion_is_offline(tmp_path):
    assert os.environ["UV_OFFLINE"] == "1"
    env = dict(os.environ, FARM_PHILLIP_BATCHED=str(tmp_path / "batch"), UV_OFFLINE="1",
               UV_PYTHON_DOWNLOADS="never", UV_NO_PROGRESS="1")
    uv = [shutil.which("uv") or str(Path.home() / ".local/bin/uv"), "run", "--no-project", "--quiet",
          "--with", "onnx", "--with", "numpy", "python", "-c"]
    # One valid, synthetic ONNX Squeeze. No published weights or slippi-ai imports.
    generate = """
from onnx import helper as h, TensorProto as T, save
node=h.make_node("Squeeze",["obs","axes"],["out"])
graph=h.make_graph([node],"toy",[h.make_tensor_value_info("obs", T.FLOAT,[1,1])],
                   [h.make_tensor_value_info("out", T.FLOAT,[1])],
                   [h.make_tensor("axes",T.INT64,[1],[0])])
save(h.make_model(graph),"toy.onnx")
"""
    probe = """
from pathlib import Path
from farm import phillip
assert phillip.os.environ["UV_OFFLINE"] == "1"
assert phillip.BATCHED == Path.cwd()/"batch"
phillip.MODELS = Path.cwd()
def check(src, dst):
    assert dst.is_file() and src.read_bytes() != dst.read_bytes()
phillip.check_batched = check
assert phillip.batched_model("toy") == Path.cwd()/"batch/toy.onnx"
"""
    failure = subprocess.run([sys.executable, "-c", probe], cwd=tmp_path,
                             env=dict(env, UV_CACHE_DIR=str(tmp_path / "empty")), capture_output=True, text=True)
    assert failure.returncode and "STOP-12" in failure.stderr and "offline" in failure.stderr.lower()
    assert not (tmp_path / "batch/toy.onnx").exists()
    result = subprocess.run([*uv, generate], cwd=tmp_path, env=env)
    if result.returncode:
        pytest.fail("STOP-12 required for missing offline dependencies")
    subprocess.run([sys.executable, "-c", probe], cwd=tmp_path, env=env, check=True)
    subprocess.run([*uv, """
import onnx
model=onnx.load("batch/toy.onnx")
onnx.checker.check_model(model)
assert model.graph.node[0].op_type == "Gather"
assert model.graph.input[0].type.tensor_type.shape.dim[0].dim_param == "batch"
"""], cwd=tmp_path, env=env, check=True)


def test_launch_bg_survives_session_and_rejects_duplicate(tmp_path):
    import time
    pkg = tmp_path / "dwm/farm"
    pkg.mkdir(parents=True)
    for p in (pkg, pkg.parent):
        (p / "__init__.py").touch()
    (pkg / "supervisor.py").write_text("""
import os,sys,time
from pathlib import Path
assert sys.argv[1:] == ["run","--exp","toy","--jobs","1"]
assert os.getsid(0) == os.getpid()
print("READY",os.getpid(),flush=True)
for _ in range(500):
    if Path("finish").exists(): break
    time.sleep(0.02)
print("DONE",flush=True)
""")
    contract = tmp_path / "experiments/toy/contract.json"
    contract.parent.mkdir(parents=True)
    contract.write_text("{}")
    run = tmp_path / "runs/toy"
    env = dict(os.environ, DWM_EXP=str(contract.parents[1]), DWM_RUNS=str(run.parent),
               PY=sys.executable, PYTHONPATH=str(tmp_path))

    def launch():
        return subprocess.run(["bash", DWM / "scripts/launch_bg.sh", "toy", "1"], env=env, cwd=tmp_path,
                              start_new_session=True, capture_output=True, text=True, timeout=8)

    def await_log(line):
        for _ in range(250):
            if line in (run / "supervisor.log").read_text().splitlines():
                return
            time.sleep(.02)
        pytest.fail((run / "supervisor.log").read_text())

    first = launch()
    try:
        assert first.returncode == 0, first.stderr
        pid = int((run / "supervisor.pid").read_text())
        await_log(f"READY {pid}")
        assert os.getsid(pid) == pid
        second = launch()
        assert second.returncode != 0 and "already active" in second.stderr
        assert int((run / "supervisor.pid").read_text()) == pid
        assert os.getsid(pid) == pid
    finally:
        (tmp_path / "finish").touch()
    await_log("DONE")
    assert (run / "supervisor.log").read_text().splitlines() == [f"READY {pid}", "DONE"]


def test_pusht_watcher_is_read_only(isolated, tmp_path, monkeypatch):
    import fcntl
    import hashlib
    import io
    from dwm.registry import pusht_watch as watcher
    from dwm.registry.records import records
    root = tmp_path / "push-t"
    sample = watcher.JC + "/actor/desarrollo/fase/decision.json"
    files = watcher.ALWAYS | {sample, watcher.J4 + "/publicas/seleccion.json",
              watcher.JC + "/a/b/c/d/decision_latest.json", watcher.JC + "/a/b/c/d/e/outside.md",
              watcher.JC + "/data.bin", watcher.JC + "/panel_actor/decision.json"}
    for name in files:
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
        os.utime(p, (watcher.CUTOFF + 120,) * 2)
    (root / watcher.J4 / "ignore.md").symlink_to(tmp_path / "not-a-report")
    out = isolated["DWM_REG"] / "pusht_watch.jsonl"
    original_open, original_lock = io.open, fcntl.flock
    opens, writes = set(), []
    def checked_open(name, mode="r", *args, **kwargs):
        path = Path(name)
        if path.is_relative_to(root):
            assert mode in ("r", "rt", "rb")
            opens.add(path.relative_to(root).as_posix())
        if any(c in mode for c in "wa+x"):
            writes.append(path)
        return original_open(name, mode, *args, **kwargs)
    def checked_lock(fd, op):
        assert Path(os.readlink(f"/proc/self/fd/{fd}")) == out
        return original_lock(fd, op)
    def state():
        return {p.relative_to(root): (p.lstat().st_mtime_ns, p.lstat().st_size, p.lstat().st_mode)
                for p in (root, *root.rglob("*"))}
    for path in [*root.rglob("*"),root]:
        if not path.is_symlink():
            path.chmod(0o555 if path.is_dir() else 0o444)
    try:
        before = state()
        monkeypatch.setattr(io, "open", checked_open)
        monkeypatch.setattr(fcntl, "flock", checked_lock)
        pending = watcher.watch(root, out, preview=True)
        assert not out.exists() and sample in pending
        assert watcher.J4 + "/publicas/seleccion.json" in pending
        assert watcher.JC + "/a/b/c/d/decision_latest.json" in pending
        assert not any(name.endswith(("outside.md","data.bin","ignore.md")) for name in opens)
        reviews = {k:dict(sha256=v["sha256"], verdicts=[]) for k,v in pending.items()}
        reviews[sample]["verdicts"].append(dict(status="cerrado", action="ninguna",
             research="sandbox", verdict="sin efecto", melee_affected=["F0"], stop=None))
        with pytest.raises(RuntimeError, match="unreviewed"):
            watcher.watch(root, out, reviews={})
        assert not out.exists()
        watcher.watch(root, out, reviews=reviews)
        watcher.watch(root, out, reviews=reviews)
        log = records(out)
        assert len(log) == 2 and log[0]["file"] == sample
        assert log[0]["sha256"] == hashlib.sha256(b"{}").hexdigest()
        assert log[1]["status"] == "sin_cambios" and log[1]["last_read_utc"].endswith("Z")
        with pytest.raises(ValueError):
            watcher.watch(root, root / "forbidden.jsonl")
        assert set(writes) == {out} and state() == before
    finally:
        root.chmod(0o755)
        for directory in root.rglob("*"):
            if directory.is_dir() and not directory.is_symlink():
                directory.chmod(0o755)
