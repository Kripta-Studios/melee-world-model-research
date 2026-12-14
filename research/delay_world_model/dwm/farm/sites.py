"""Registry for the two technical experiments in the dated WSL1 amendment.

A second device needs its own complete profile. The original, interrupted
allocation is evidence only. No local worker may impersonate a cloud worker.
"""
import os
from pathlib import Path

from dwm.registry.records import file_sha, sha

WSL_SMOKE = "F0-smoke-WSL1"
WSL_PROFILE = "F0-profile-WSL1"
WSL_GPU = "NVIDIA GeForce RTX 5070 Ti Laptop GPU"
LOCAL_TECHNICAL = (WSL_SMOKE, WSL_PROFILE)
TECHNICAL = ("F0-smoke", "F0-profile", *LOCAL_TECHNICAL)
ORIGINS = dict(zip(LOCAL_TECHNICAL, TECHNICAL[:2], strict=True))
LOSS = "4152c6eded75c525a5b52cc814d89a0c33d26d44d94b7af9d53b4e798b1fc292"
LOST_CELL = "2ff6a477de9a1e39884a00128ad29401a5bec8dfb265dd5ba45fd548b5971815"
ATTEMPT = "9b295e9692ee6cd5921fad0931ca66b3b77eada6ae29ec6940c216fccc586024"
RESOLUTION = "d3bbaf8340298b04f03f04487a6e1d0a2d0754ecc7c702221c1e765d2551aea9"
LIBRARY = "b48b816746c0b189482ec7df7b37b6aae6a3faa07eb639e10fa2a1241b06d481"
CLOUD_FIELDS = {"execution_site", "worker_rev", "inventory_sha256", "image_sha256", "sim_binary_source_sha"}


def origin(exp):
    return ORIGINS.get(exp, exp)


def location():
    return dict(location="WSL", gpu=WSL_GPU, version=1, recovery_sha256=LOSS)


def validate_site(cell):
    if cell["exp_id"] in LOCAL_TECHNICAL:
        data = location()
        if (CLOUD_FIELDS.intersection(cell) or cell.get("sim_binary_sha") != LIBRARY
                or cell.get("local_site") != data or cell.get("local_site_sha256") != sha(data)
                or sha(cell["local_site"]) != sha(data)
                or cell["seed_group"] != origin(cell["exp_id"]) or cell["split"] != "technical"
                or cell["exec_mode"] != "sim-tape" or cell["simlog"] is not False
                or cell["telemetry"] is not True):
            raise ValueError("invalid WSL1 site or technical protocol")
    elif {"local_site", "local_site_sha256"}.intersection(cell):
        raise ValueError("unexpected technical site outside WSL1")


def require_local(exp):
    if exp not in LOCAL_TECHNICAL:
        return
    from dwm.farm import integrity, monitor, supervisor
    if any(k.startswith("DWM_CLOUD_") or k in {"DWM_PLACEMENT_SHA", "DWM_RUNTIME_SHA"} for k in os.environ):
        raise ValueError("WSL1 forbids a cloud execution context")
    library = Path(os.environ["MELEE_SIM"]) / "build/melee_core/python-release/libmelee_core.so"
    if (library.resolve(strict=True) != library or file_sha(library) != LIBRARY
            or os.environ.get("MSL_CORE_LIBRARY", str(library)) != str(library)):
        raise ValueError("WSL1 requires the original simulation binary")
    evidence = integrity.verified_bundle(integrity.experiment("F0"), "lost_es.sha256", ("lost_es.json",))
    loss = integrity.strict_json(evidence["lost_es.json"])
    if (sha(loss) != LOSS or loss.get("cell_id") != LOST_CELL or loss["attempt_id"] != 1
            or loss["received"] is not False or loss["recovery_possible"] is not False):
        raise ValueError("wrong Es interruption record")
    root = supervisor.run_root("F0-profile")
    if supervisor.state_of(root) != "interrupted":
        raise RuntimeError("original allocation is not archived")
    attempts = supervisor.attempts(root)
    history = monitor._history(root)
    if (not attempts or sha(attempts[-1]) != ATTEMPT or sha(attempts[:-1]) != loss["previous_attempts_sha256"]
            or not history or history[-1]["sha256"] != RESOLUTION or history[-1]["event"] != "RESOLVED"):
        raise ValueError("unverified prior Es attempt or incident review")
    if (attempts[-1]["loss_sha256"] != LOSS or attempts[-1]["status"] != "FAILED"
            or attempts[-1]["cell_id"] != LOST_CELL or attempts[-1]["attempt_id"] != 1):
        raise ValueError("unverified link to original Es")
    if (root / LOST_CELL / "attempt-1").exists() or (root / LOST_CELL / "attempt-2").exists():
        raise ValueError("unexpected later cloud delivery")


def prepare_revision(exp, rev):
    if exp not in LOCAL_TECHNICAL:
        return rev
    require_local(exp)
    if CLOUD_FIELDS.intersection(rev) or {"local_site", "local_site_sha256"}.intersection(rev):
        raise ValueError("cannot reuse a remote or previously stamped revision")
    payload = location()
    return dict(rev, local_site=payload, local_site_sha256=sha(payload))


def compare_design(local, remote):
    """Match the preregistered cells by design, never by outcomes."""
    exp = local["exp_id"]
    parent = origin(exp)
    if exp not in LOCAL_TECHNICAL or remote["exp_id"] != parent:
        raise ValueError("WSL1 needs the original cohort of the same experiment")
    if (local["pair_group"] != exp or remote["pair_group"] != parent
            or set(local) != set(remote) or local["campaign_seed"] != 1
            or local["decisions"] or remote["decisions"]):
        raise ValueError("wrong cohort or decisions")
    if any(local[k] != remote[k] for k in set(local) - {"exp_id", "pair_group", "code_rev", "cells"}):
        raise ValueError("different experiment design")
    reserved = CLOUD_FIELDS | {"local_site", "local_site_sha256", "code_rev", "env", "sim_binary_sha",
                              "pair_group", "exp_id"}

    def compare_rows(contract, on_device):
        rows = []
        for key, cell in contract["cells"].items():
            if (sha(cell) != key or cell["code_rev"] != contract["code_rev"]
                    or cell["exp_id"] != contract["exp_id"] or cell["pair_group"] != contract["pair_group"]):
                raise ValueError("foreign cell in the comparison")
            if on_device:
                validate_site(cell)
            elif (cell.get("execution_site") != "RunPod-RTX4090"
                    or cell.get("sim_binary_source_sha") != LIBRARY or not CLOUD_FIELDS.issubset(cell)
                    or {"local_site", "local_site_sha256"}.intersection(cell)):
                raise ValueError("invalid cloud provenance")
            rows.append(sha({k: v for k, v in cell.items() if k not in reserved}))
        expected = 1 if exp == WSL_SMOKE else 7
        if not len(rows) == len(set(rows)) == expected:
            raise ValueError("unexpected technical coverage")
        return sorted(rows)

    if compare_rows(local, True) != compare_rows(remote, False):
        raise ValueError("WSL1 differs from original policy, weights or conditions")
