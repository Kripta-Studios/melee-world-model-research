"""Canonical R3 constants. Real data access always passes through the registry."""

import os
from pathlib import Path
import json

D_TRAIN = (0, 1, 2, 4, 6, 12)
D_HELD = (3, 8, 18)
LOSS_STEPS_SPARSE = (1, 2, 4, 6, 12)
LOSS_STEPS_DENSE12 = tuple(range(1, 13))
HIST = 16
NC = 33
NC61 = 61
CHOSEN, CTRL, CTRL_VISIBLE = 13, 14, 15
QLIM_MAX = 12
BLOCK_MODES = ("B48", "B96p", "simtraj24", "simtraj12", "hist_e41")
SEED_RANGES = {
    "hist_e41": (0, 63),
    "historical": (10000, 10199),
    "historical_smoke": (20000, 20003),
    "F0-smoke": (20008, 20015),
    "F0ab": (20048, 20095),
    "F0c": (20096, 20143),
    "F0-profile": (20144, 20191),
    "historical_scale": (30000, 30031),
    "F3b": (30096, 30191),
    "F3a": (30192, 30287),
    "F3a-amp": (30288, 30383),
    "F3b-amp": (30384, 30479),
    "F3a-q": (30480, 30575),
    "SIMTRAJ": (31000, 31431),
    "dagger": (31432, 31999),
    "F4a": (32000, 32047),
    "F4panel": (32048, 32999),
    "bank": (33000, 33999),
    "F5-Y": (34000, 34999),
    "F5-1": (35000, 35143),
    "F5-2": (35144, 35335),
    "F5-N2": (35336, 35383),
    "F5-3": (36000, 36911),
    "F6-C": (37000, 37911),
    "Dolphin": (38000, 38999),
    "F6": (40000, 41999),
    "F6-R": (42000, 42999),
    "rl_train": (1000000, 1999999),
}
RESERVED_NAMES = frozenset({"fox_d18_ditto_v4", "fox_d18_imitation_v3"})
ARM_SPECS = {
    "A0": "A", "A": "A", "E-full": "Efull", "E-matched": "Ematched",
    "Ea": "Ea", "Es": "Es", "Xp": "Xp", "Xq": "Xq", "Xz": "Xz",
    **dict.fromkeys(("S", "S-geo", "L0", "L2-Z", "H", "H-RND", "H-SUP"), "M"),
}


def reserved_hashes():
    """SHA identities, never alias strings. Before inspection no rival is trusted."""
    if not os.environ.get("DWM_REG"):
        return frozenset()
    path = Path(os.environ["DWM_REG"]) / "rivals.json"
    if not path.exists():
        return frozenset()
    records = json.loads(path.read_text(encoding="utf-8"))
    return frozenset(record["sha256"] for record in records.values() if record["reserved"])


RESERVED_RIVALS = reserved_hashes()


def assert_d_allowed(D, phase):
    from dwm.registry.access import require
    if type(D) is not int or not 0 <= D <= 18:
        raise ValueError(f"invalid delay {D!r}")
    if D in D_HELD:
        require("D_HELD", phase=phase)
