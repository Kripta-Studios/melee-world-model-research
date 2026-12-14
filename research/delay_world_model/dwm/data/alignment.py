"""Independent implementation of E0 jump conditioning and a registered restricted baseline."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import numpy as np

from dwm.data.leak import authority, partition, register_e0
from dwm.registry import access
from dwm.registry.records import sha, publication, canonical, file_sha

GROUND = (14, 15, 16, 17, 18, 20, 21, 39, 40, 41)


def jump_lags(frame_id, buttons_phys, action):
    result = Counter()
    for port in range(2):
        poses = action[:,port].astype(np.int64)
        held = (buttons_phys[:,port].astype(np.int64) & 0x0C00) != 0
        pressed = held & ~np.r_[False, held[:-1]] & (frame_id >= 0)
        available = np.r_[False, np.isin(poses[:-1], GROUND)]
        entry = np.r_[False, (poses[1:] == 24) & (poses[:-1] != 24)]
        events = np.flatnonzero(pressed & available)
        for f in events[(events >= 4) & (events+6 < len(frame_id))]:
            times = np.flatnonzero(entry[f-3:f+7])
            result[int(times[0])-3 if times.size else "none"] += 1
    return result


def reference():
    e0 = Path(authority().PILOT) / "e0/adapter_checks.py"
    spec = importlib.util.spec_from_file_location("dwm_e0_alignment", e0)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def restricted():
    meta = register_e0()
    old = reference()
    root = Path(authority().PARSED_DIRS_DEFAULT[0])
    counts, ids = Counter(), Counter()
    per_game = {}
    for digest, split in sorted(meta["e0"].items()):
        if split != partition(digest) or split not in ("train", "val_a"):
            raise access.AccessDenied("invalid E0 cohort", "jump")
        path = root / (digest+".npz")
        if path.is_symlink() or path.resolve().parent != root.resolve():
            raise ValueError("unexpected E0 path")
        with access.load_split("e0_allowed", np.load, path, allow_pickle=False,
                               phase="F1", game_sha=digest) as z:
            if json.loads(str(z["meta_json"]))["sha1"] != digest:
                raise ValueError("incorrect replay identity")
            frame, buttons, action = z["frame_id"], z["buttons_phys"], z["action"]
        trial = jump_lags(frame, buttons, action)
        check = Counter()
        for p in (0,1):
            a = action[:,p].astype(np.int64)
            eligible = np.zeros(len(a), bool)
            eligible[1:] = np.isin(a[:-1], list(old.GROUND_ACTIONABLE))
            held = (buttons[:,p].astype(np.int64) & (old.BTN_X | old.BTN_Y)) != 0
            check.update(old.lag_histogram(old.edges(held) & (frame >= 0), a, eligible, old.KNEEBEND))
        if trial != check:
            raise ValueError("E0 lag histogram differs")
        counts.update(trial)
        ids[split] += 1
        per_game[digest] = {str(k):v for k,v in trial.items()}
    return dict(schema="dwm-jump/1", games=dict(ids), count=sum(counts.values()),
                lags={str(k):v for k,v in counts.items()}, fraction=counts[0]/sum(counts.values()),
                per_game_sha256=sha(per_game), allowed_sha256=sha(meta["e0"]),
                reference_sha256=file_sha(Path(old.__file__)))


def baseline():
    result = restricted()
    path = access.registry() / "baselines/jump_e0_train_va.json"
    if path.exists():
        if path.is_symlink() or path.read_bytes() != canonical(result):
            raise ValueError("jump baseline changed")
    else:
        publication(path,canonical(result))
    return result


if __name__ == "__main__":
    print(json.dumps(baseline(), sort_keys=True))
