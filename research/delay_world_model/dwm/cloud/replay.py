"""Temporary access to the exact Arena directory expected by the unmodified checkout."""
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from dwm.cloud import runtime as rt
from dwm.registry.records import file_sha, sha

ARENA = Path("vendor/Faynt-Tournament/weights/Faynt-10M-Arena")
HISTORICAL = Path("projects/ai/melee-llm") / ARENA
TREES = ("melee-llm-base", "melee-llm-dwm")


def _arena(g):
    source = g / "melee-llm" / ARENA
    if source.resolve(strict=True) != source or not source.is_dir():
        raise ValueError("unexpected Arena path")
    files = list(source.iterdir())
    if (len(files) != 10 or any(p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1 for p in files)
            or sha({p.name: file_sha(p) for p in files}) != rt.MODEL_HASH["Arena"]):
        raise ValueError("unexpected Arena contents")
    return source


@contextmanager
def child(session, checkout, tmp, env):
    """Prepare a fresh subprocess without aliasing the checkout or changing the parent HOME."""
    g = session / "farm"
    if (checkout.parent != g or checkout.name not in TREES or checkout.resolve(strict=True) != checkout
            or env["G"] != str(g) or env["DWM_FIXTURE_SOURCE"] != str(checkout)
            or env["MELEE_LLM_LIVE"] != str(g / TREES[1])
            or tmp.parent != session / "tmp" or tmp.resolve(strict=True) != tmp or any(tmp.iterdir())
            or (session / "deps").resolve(strict=True) != session / "deps"):
        raise ValueError("unexpected replay environment")
    source = _arena(g)
    settings = dict(env, PYTHONPATH=env["PYTHONPATH"] + os.pathsep + str(session / "deps"))
    link = None
    if checkout.name == TREES[0]:
        home = tmp / "home"
        home.mkdir(mode=0o700)
        link = home / HISTORICAL
        link.parent.mkdir(parents=True, mode=0o700)
        if link.parent.resolve(strict=True) != link.parent:
            raise ValueError("unexpected historical directory")
        link.symlink_to(source, target_is_directory=True)
        settings["HOME"] = str(home)

    def verify():
        if link is not None and (not link.is_symlink() or link.readlink() != source
                                 or link.resolve(strict=True) != source or list(link.parent.iterdir()) != [link]):
            raise ValueError("unexpected historical Arena alias")

    verify()
    try:
        yield settings
    finally:
        verify()
        if _arena(g) != source:
            raise ValueError("Arena changed during historical replay")


def _load():
    import torch
    from transformers import AutoModel
    from dwm.fixtures import replay_source
    from farm import common, faynt
    from melee_llm.bots import neutral2_policy
    checkout = replay_source(os.environ["DWM_FIXTURE_SOURCE"])
    if (os.environ["CUDA_VISIBLE_DEVICES"] != "" or any(
            not Path(module.__file__).resolve().is_relative_to(checkout)
            for module in (common, faynt, neutral2_policy))):
        raise ValueError("expected isolated CPU replay")
    source = _arena(Path(os.environ["G"]))
    path = Path(faynt.weights("10M-Arena"))
    if (path.resolve(strict=True) != source
            or (checkout.name == TREES[0] and path != Path.home() / HISTORICAL)):
        raise ValueError("wrong replay weights")
    model = AutoModel.from_pretrained(str(path), trust_remote_code=True, local_files_only=True).eval()
    size = sum(p.numel() for p in model.parameters())
    if not size or any(p.device.type != "cpu" for p in model.parameters()) or torch.cuda.is_initialized():
        raise ValueError("wrong CPU replay model")
    print("verified Arena", checkout.name, rt.MODEL_HASH["Arena"], size, flush=True)


def check_cpu(session):
    from dwm.fixtures import replay_source, _replay_environment
    if os.environ.get("DWM_CLOUD_WORKER") or os.environ["CUDA_VISIBLE_DEVICES"] != "" or session == rt.ROOT:
        raise ValueError("this preflight is local only")
    for tree in TREES:
        root = replay_source(session / "farm" / tree)
        with tempfile.TemporaryDirectory(dir=session / "tmp") as tmp:
            with child(session, root, Path(tmp), _replay_environment(root)) as settings:
                subprocess.run([sys.executable, "-B", "-m", "dwm.cloud.replay"], check=True,
                               env=settings, cwd=root, stdin=subprocess.DEVNULL)
    return list(TREES)


if __name__ == "__main__":
    _load()
