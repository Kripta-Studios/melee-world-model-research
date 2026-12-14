"""Read the player's effective delay at startup. No decisions or games are requested."""
import os
from pathlib import Path
from dwm.contract import RESERVED_NAMES
from dwm.registry import access, runtime
from dwm.registry.records import canonical, file_sha, publication, sha
from dwm.registry.rival_history import NAMES, audit, report


def checked_paths():
    g = Path(os.environ["G"]).resolve()
    md = Path(os.environ["MD"]).resolve()
    models = (md/"vendor/slippi-ai/models").resolve(strict=True)
    cache = Path(os.environ["FARM_PHILLIP_BATCHED"])
    if (md != g/"melee-llm-dwm" or Path(os.environ["MELEE_LLM_LIVE"]).resolve() != md or
            models not in (g/"weights/phillip", g/"melee-llm/vendor/slippi-ai/models") or
            cache.is_symlink() or cache.resolve() != g/"dwm-phillip-batched"):
        raise ValueError("unexpected Phillip root or cache")
    return models, cache


def inspect_one(name):
    if name not in NAMES:
        raise ValueError("unknown metadata subject")
    runtime.preflight()
    from farm.remote import RemoteBrain
    models, cache = checked_paths()
    path, batched = models/(name+".onnx"), cache/(name+".onnx")
    if path.is_symlink() or batched.is_symlink():
        raise ValueError("unexpected weight link")
    before = file_sha(path)
    child = RemoteBrain("phillip", "phillip:" + name, [(0, 1)], threads=1)
    try:
        delay = child.delay
        if type(delay) is not int or delay < 0:
            raise ValueError("agent did not supply a valid native delay")
        profile = child.profile
        if (not profile or not profile["agent_name"] or profile["console_delay"] != 0
                or profile["temperature"] != 1.0 or type(profile["name_code"]) is not int):
            raise ValueError("missing or unexpected agent conditioning")
        if name == "fox_d18_imitation_v3" and (
                profile["agent_name"] != "Master Player" or profile["name_code"] != 1
                or profile["name_source"] != "nametags.DEFAULT_NAME" or profile["rating"] is not None):
            raise ValueError("imitation profile differs from the vendor default")
    finally:
        child.close()
    if child.proc.returncode != 0:
        raise RuntimeError("inspection child exited abnormally")
    if file_sha(path) != before:
        raise RuntimeError("model changed during inspection")
    return dict(sha256=before, batched_sha256=file_sha(batched), delay=delay, character="FOX",
                profile=profile, profile_sha256=sha(profile),
                vendor_sha256={k:file_sha(Path(os.environ["MD"])/"vendor/slippi-ai/slippi_ai"/k)
                               for k in ("eval_lib.py","nametags.py")},
                reserved=name in RESERVED_NAMES, source="RemoteBrain.delay", method="handshake", games=0)


def publish_once(path, content):
    if path.is_symlink():
        raise ValueError("unexpected link in metadata output")
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError("metadata changed, review before updating")
    else:
        publication(path, content)


def build(names, out):
    reg = access.registry()
    if out.is_symlink() or out.resolve() != (reg/"rivals.json").resolve() or tuple(names) != NAMES:
        raise ValueError("expected the R3 rivals and canonical registry path")
    runtime.preflight()
    rivals = {}
    for name in names:
        metadata = inspect_one(name)
        rivals[name] = metadata
        print(name, "D", metadata["delay"], "sha256", metadata["sha256"], flush=True)
    if len({v["sha256"] for v in rivals.values()}) != len(names):
        raise ValueError("a physical model appears twice in the design")
    history = audit(rivals)
    folder = Path(os.environ["DWM_EXP"]) / "F0"
    publish_once(reg/"rival_history.json", canonical(history))
    publish_once(folder/"RIVALS.md", report(history))
    publish_once(out, canonical(rivals))
    print("history", {k: v["state"] for k, v in history["matches"].items()})
    return rivals
