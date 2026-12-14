"""The fixed single-job entry point for a verified projection. This is copied as bootstrap.py."""
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback


def _link(path, target):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.is_symlink():
        path.symlink_to(target)
    if path.readlink() != target or path.resolve(strict=True) != target.resolve(strict=True):
        raise ValueError("unexpected runtime link")


def setup(root, payload, *, diagnostic):
    if (root != root.resolve(strict=True) or Path(__file__).resolve() != root / "bootstrap.py"
            or ("ANTHROPIC_API_KEY" in os.environ) or "RUNPOD_API_KEY" in os.environ
            or not diagnostic and root != Path("/workspace/session")):
        raise ValueError("invalid bootstrap environment")
    if diagnostic and (os.environ.get("CUDA_VISIBLE_DEVICES") != "" or root == Path("/workspace/session")
                       or root.name != "session" or not root.parent.name.startswith("payload12-")):
        raise ValueError("diagnostics are local CPU only")
    manifest = root / "inventory.json"
    if (manifest.is_symlink() or hashlib.sha256(manifest.read_bytes()).hexdigest() != payload["inventory_sha256"]):
        raise ValueError("unapproved runtime inventory")
    g, lib = root / "farm", root / "deps"
    dwm, md, sim = g / "dwm-code", g / "melee-llm-dwm", g / "melee-brute"
    pilot = g / "w/pilot/e1"
    proj = g / "w/research/delay_world_model"
    home, hf, tmp = root / "home", root / "hf", root / "tmp"
    for folder in (home, hf, tmp, root / "cache", hf / "modules", g / "dwm-runs", g / "dwm-ckpt",
                   g / "dwm-simlog", proj / "experiments"):
        folder.mkdir(exist_ok=True, mode=0o700)
        if folder.resolve(strict=True) != folder:
            raise ValueError("unexpected runtime directory")
    vendor = g / "melee-llm/vendor"
    for folder in (md, g / "melee-llm-base"):
        _link(folder / "vendor", vendor)
    for project in ("Faynt-Tournament", "slippi-ai"):
        _link(vendor / project / ".venv/bin/python", Path(sys.executable))
    _link(vendor / "slippi-ai/slippi_ai", lib / "slippi_ai")
    registry = proj / "registry"
    for log in ("access_log.jsonl", "test_gates.jsonl"):
        path = registry / log
        if not path.exists():
            path.touch(mode=0o600, exist_ok=False)
        if path.is_symlink() or not path.is_file():
            raise ValueError("invalid worker registry")
    python_paths = (dwm, md / "train", md, sim, pilot, lib)
    settings = dict(G=g, DWM=dwm, MD=md, MELEE_SIM=sim, MSL_DATA_DIR=g / "msl-data", MELEE_LLM_LIVE=md,
                    MSL_CORE_LIBRARY=sim / "build/melee_core/python-release/libmelee_core.so",
                    DWM_DATA=g / "dwm-data", DWM_RUNS=g / "dwm-runs", DWM_SIMLOG_DIR=g / "dwm-simlog",
                    DWM_REG=registry, DWM_EXP=proj / "experiments", DWM_CKPT=g / "dwm-ckpt",
                    HOME=home, TMPDIR=tmp, HF_HOME=hf, HF_MODULES_CACHE=hf / "modules", XDG_CACHE_HOME=root / "cache",
                    PY=sys.executable, PYTHONUNBUFFERED=1, PYTHONDONTWRITEBYTECODE=1, PYTHONNOUSERSITE=1,
                    PYTHONPATH=os.pathsep.join(map(str, python_paths)), UV_OFFLINE=1, PIP_DISABLE_PIP_VERSION_CHECK=1,
                    PIP_NO_INDEX=1, TRANSFORMERS_OFFLINE=1, HF_HUB_OFFLINE=1, HF_HUB_DISABLE_TELEMETRY=1,
                    HF_HUB_DISABLE_IMPLICIT_TOKEN=1, ORT_DISABLE_TELEMETRY=1, DO_NOT_TRACK=1,
                    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1, PYTEST_ADDOPTS="-p no:cacheprovider --color=no --tb=short -rP",
                    FARM_PHILLIP_BATCHED=g / "dwm-phillip-batched",
                    DWM_EXTRA_PYTHONPATH=os.pathsep.join(map(str, (dwm, pilot, lib))),
                    DWM_RUNTIME_SHA=payload["inventory_sha256"])
    if not diagnostic:
        settings["DWM_CLOUD_WORKER"] = "session"
    os.environ.update({k: str(v) for k, v in settings.items()})
    sys.path[0:0] = list(map(str, python_paths))
    os.chdir(dwm)


def main():
    job, request, out = sys.argv[1:]
    out = Path(out)
    root = Path.cwd()
    os.umask(0o077)
    with (out / "bootstrap.log").open("xb", buffering=0) as log:
        os.dup2(log.fileno(), sys.stdout.fileno())
        os.dup2(log.fileno(), sys.stderr.fileno())
        try:
            raw = Path(request).read_bytes()
            payload = json.loads(raw)
            setup(root, payload, diagnostic=job == "diagnostic")
            from dwm.cloud import worker
            from dwm.registry.records import canonical
            if canonical(payload) != raw:
                raise ValueError("noncanonical request")
            return worker.run(root, job, payload, out)
        except Exception:
            traceback.print_exc()
            return 125


if __name__ == "__main__":
    sys.exit(main())
