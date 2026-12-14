"""Guard real data and campaign resources *before* opening any data file."""
import argparse
import contextlib
import contextvars
import importlib.util
import json
import os
from pathlib import Path
import sys

from dwm.registry.records import records, append, utc, code_revision, publication, canonical, file_sha
from dwm.farm.sites import LOCAL_TECHNICAL


class AccessDenied(PermissionError):
    def __init__(self, stop, resource):
        self.stop = stop
        self.resource = resource
        super().__init__(f"{resource} requires {stop}")


STOPS = {"STOP-" + str(i) for i in range(13)} | {"STOP-A", "STOP-B", "STOP-Ca", "STOP-C"}
PHASE_STOPS = {
    **dict.fromkeys(LOCAL_TECHNICAL, ()),
    **dict.fromkeys(("F0", "F0a", "F0b", "F0c", "F0-smoke", "F0-profile", "F1"), ()),
    **dict.fromkeys(("F2", "F2-1", "F2-2", "F2-3", "SIMTRAJ", "F3a", "F3a-q", "F4a", "F5-Y"), ("STOP-A",)),
    "F3a-amp": ("STOP-A", "STOP-Ca"),
    **dict.fromkeys(("F3b", "F3b-amp", "F3b-alt"), ("STOP-A", "STOP-B", "STOP-Ca")),
    **dict.fromkeys(("F4b", "F4c", "F4d", "F4c-collect", "F4d-collect", "F4e"), ("STOP-C",)),
    "F4f-eval": ("STOP-C", "STOP-4"),
    **dict.fromkeys(("F5-1", "F5-2", "F5-3", "F5-N2"), ("STOP-5",)),
    "F5-4": ("STOP-5", "STOP-6"),
    **dict.fromkeys(("F6-1", "F6-2", "F6-C"), ("STOP-10", "STOP-5")),
    "F6-R": ("STOP-11", "STOP-10", "STOP-5"),
}
RANGES = {
    "F0-smoke": (), "F0-profile": (), "F0ab": (), "F0c": (),
    "F4panel": ("STOP-C",), "dagger": ("STOP-C",), "bank": ("STOP-A",),
    "Dolphin": ("STOP-6",), "rl_train": ("STOP-4",), "hist_e41": ("STOP-A",),
    "F6": ("STOP-10",), **PHASE_STOPS,
}
B_SPLITS = {"V_b", "val_b", "rpar_val"}
SEALED = {"test", "retired", "independent", "E0", "E1", "test_retired", "test_independent"}
STOP_RESOURCES = {"D_HELD": "STOP-5", "reserved_rival": "STOP-10",
                  **dict.fromkeys(B_SPLITS, "STOP-B")}
PUBLIC = {"train", "val_a", "V_a", "rpar_val_a", "rpar_train", "metadata", "train_yoshi", "val_a_yoshi"}
FREEZES = {"STOP-B": "candidates_stopB", "STOP-5": "core_stop5",
           "STOP-10": "core_stop5", "STOP-11": "replicas_F6-R"}
_CLOSURE = contextvars.ContextVar("closure", default=False)


def registry():
    root = Path(os.environ["DWM_REG"])
    expected = Path(os.environ["G"]) / "w/research/delay_world_model/registry"
    if root.resolve(strict=True) != expected.resolve(strict=True) or root.is_symlink():
        raise AccessDenied("unique registry", "DWM_REG")
    return root


def access_log():
    log = registry() / "access_log.jsonl"
    if not log.is_file() or log.is_symlink():
        raise AccessDenied("unique registry", "access log")
    return log


def opened(stop):
    return any(r.get("event") == "open" and r.get("stop") == stop for r in records(access_log()))


def need(stop, resource):
    if not opened(stop):
        raise AccessDenied(stop, resource)


def done(task):
    return {r["task"]: r["estado"] for r in records(registry() / "task_log.jsonl")}.get(task) == "DONE"


def assert_e1_authority():
    authority = Path(os.environ["G"]) / "w/pilot/e1/e1common.py"
    try:
        actual = importlib.util.find_spec("e1common")
        module = sys.modules.get("e1common")
        expected = authority.resolve(strict=True)
        if (not actual or not actual.origin or Path(actual.origin).resolve(strict=True) != expected
                or (module is not None and Path(module.__file__).resolve(strict=True) != expected)):
            raise ValueError("wrong origin")
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        raise AccessDenied("permanent E1 seal", "e1common authority") from exc
    return expected


def log_read(resource, phase, **meta):
    append(access_log(), {"utc": utc(), "event": "read", "resource": resource, "phase": phase, **meta})


def require(resource, *, phase=None, game_sha=None, record=True):
    if resource in SEALED:
        raise AccessDenied("permanent seal", resource)
    if resource in STOP_RESOURCES:
        need(STOP_RESOURCES[resource], resource)
    elif resource == "e0_allowed":
        # The allow-list is computed by intersection with the E1 metadata.
        path = registry() / "baselines/e0_allowed.json"
        if not game_sha or not path.is_file() or path.is_symlink():
            raise AccessDenied("E0 train or V_a only", resource)
        allowed = json.loads(path.read_text())
        if allowed.get(game_sha) not in {"train", "val_a"}:
            raise AccessDenied("E0 train or V_a only", resource)
    elif resource in PHASE_STOPS:
        for stop in PHASE_STOPS[resource]:
            need(stop, resource)
    elif resource not in PUBLIC:
        raise AccessDenied("unregistered", resource)
    if record:
        log_read(resource, phase, **({"game_sha": game_sha} if game_sha is not None else {}))


@contextlib.contextmanager
def joint_closure():
    """A consumed claim survives a crash. Re-entry requires an explicit amendment."""
    need("STOP-B", "val_b")
    from dwm.registry.frozen import verify
    verify("candidates_stopB")
    publication(registry() / "frozen/val_b.claim", canonical({"utc": utc(), "code_rev": code_revision()}))
    token = _CLOSURE.set(True)
    try:
        yield
    finally:
        _CLOSURE.reset(token)


def load_split(split, loader, *args, phase=None, game_sha=None, **kwargs):
    require(split, phase=phase, game_sha=game_sha, record=False)
    if split in B_SPLITS and not _CLOSURE.get():
        raise AccessDenied("single STOP-B closure", split)
    log_read(split, phase, game_sha=game_sha)
    return loader(*args, **kwargs)


def require_seeds(group, start, count, *, phase, record=True):
    from dwm.contract import SEED_RANGES
    if group not in RANGES or group not in SEED_RANGES or type(start) != int or type(count) != int or count < 1:
        raise AccessDenied("unregistered seed block", group)
    lo, hi = SEED_RANGES[group]
    if not lo <= start <= start + count - 1 <= hi:
        raise AccessDenied("outside seed block", group)
    for stop in RANGES[group]:
        need(stop, group)
    extra = {"F0-smoke": ("T-F0-07",), "F0-profile": ("T-F0-07",), "F0ab": ("T-F0-07",),
             "F0c": ("T-F0-07",), "SIMTRAJ": ("T-F0-13",), "F3a-q": ("T-F2-04",),
             "bank": ("T-F0-11", "T-F2-02")}
    for task in extra.get(group, ()):
        if not done(task):
            raise AccessDenied(task, group)
    if record:
        log_read(group, phase, seed0=start, games=count)


def check_phase(phase, *, check_contract=True):
    require(phase, phase=phase, record=False)
    if phase == "F6-C" and not (Path(os.environ["DWM_EXP"]) / "F6-1/CLOSED.json").is_file():
        raise AccessDenied("closed F6-1", phase)
    if phase.startswith(("F5-", "F6-")) and phase != "F5-Y":
        from dwm.registry.frozen import verify
        verify("core_stop5")
        if phase == "F6-R":
            verify("replicas_F6-R")
    if phase in PHASE_STOPS and check_contract:
        path = Path(os.environ["DWM_EXP"]) / phase / "contract.json"
        if path.is_file():
            from dwm.farm.campaign import load_contract, check_resources
            check_resources(load_contract(phase), record=False)


def _check_preconditions(stop):
    from dwm.registry.frozen import verify
    tasks = {"STOP-A": "T-F0-17", "STOP-B": "T-F2-09a", "STOP-Ca": "T-F0-17",
             "STOP-C": "T-F3-03", "STOP-10": "T-F6-01", "STOP-11": "T-F6-03"}
    if stop in tasks and not done(tasks[stop]):
        raise AccessDenied(tasks[stop], stop)
    if stop == "STOP-Ca" and not (Path(os.environ["DWM_EXP"]) / "F3a/REPORT.md").is_file():
        raise AccessDenied("F3a report", stop)
    if stop == "STOP-5" and not all(done(t) for t in ("T-F3-03", "T-F4-09", "T-F0-15b")):
        raise AccessDenied("registered W* and C* with current Push-T review", stop)
    if stop in FREEZES:
        manifest = FREEZES[stop]
        verify(manifest, record=False)
        history = records(registry() / "test_gates.jsonl")
        gates = [g for g in history if g["gate"] == "G-CONGELACION" and g["code_rev"] == code_revision()]
        path = registry() / "frozen" / (manifest + ".sha256")
        stamp = [r for r in records(access_log()) if r.get("event") == "verified" and
                 r.get("manifest") == manifest and r.get("sha256") == file_sha(path)]
        if not gates or not gates[-1]["passed"] or not stamp or gates[-1]["fecha_utc"] < stamp[0]["utc"]:
            raise AccessDenied("verified freeze followed by G-CONGELACION", stop)


def open_stop(stop, note, *, authority="delegated_council"):
    if stop not in STOPS or not note.strip() or authority not in {"delegated_council", "user"}:
        raise ValueError("known STOP, authority and decision record required")
    if opened(stop) and stop in FREEZES:
        raise ValueError("opening already recorded")
    _check_preconditions(stop)
    append(access_log(), {"utc": utc(), "event": "open", "stop": stop, "note": note,
                          "authority": authority, "code_rev": code_revision()})


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("check")
    check.add_argument("--phase", required=True)
    check.add_argument("--expect-denied")
    opening = sub.add_parser("open")
    opening.add_argument("--stop", required=True, choices=sorted(STOPS))
    opening.add_argument("--note", required=True)
    opening.add_argument("--authority", choices=("delegated_council", "user"), default="delegated_council")
    args = parser.parse_args()
    if args.action == "open":
        open_stop(args.stop, args.note, authority=args.authority)
        print("decision recorded", args.stop)
        return
    try:
        check_phase(args.phase)
    except AccessDenied as exc:
        if exc.stop == args.expect_denied:
            print("expected denial", args.phase, exc.stop)
            return
        raise SystemExit(str(exc))
    if args.expect_denied:
        raise SystemExit("unexpected authorization")
    print("authorized", args.phase)


if __name__ == "__main__":
    main()
