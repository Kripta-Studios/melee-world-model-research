"""R3 experimental cells. Pure design, independent of weights and outcomes."""
from dataclasses import dataclass
from itertools import product

from dwm.contract import D_TRAIN, SEED_RANGES
from dwm.farm.integrity import SIZES
from dwm.farm.sites import LOCAL_TECHNICAL, origin

IDS = """F0-smoke F0-profile F0a F0b F0c SIMTRAJ F3a F3a-amp F3a-q F4a F3b F3b-amp F3b-alt
F4b F4c-collect F4c F4d-collect F4d F4e F4f-eval F5-1 F5-2 F5-3 F5-N2 F5-Y F6-1 F6-2 F6-C F6-R""".split()
GROUP = {"F0a": "F0ab", "F0b": "F0ab", "F3b-alt": "F3b", "F6-1": "F6", "F6-2": "F6",
         **dict.fromkeys(("F4b", "F4c", "F4d", "F4e", "F4f-eval"), "F4panel")}
SEEDS = {**GROUP, "F4c-collect": "dagger", "F4d-collect": "dagger"}
CONTROLS = ("arena", "base")
RESERVED = ("ditto_v4", "imitation_v3")
COLLECTION = ("SIMTRAJ", "F4c-collect", "F4d-collect")


@dataclass(frozen=True)
class Cell:
    arm: str
    d: int
    rival: str
    start: int
    mode: str = "B48"
    own: int = 1
    seed: int = 0
    orientation: str = "AB"
    selector: str = "sample"
    split: str = "evaluation"
    world_seed: int = 0
    character: str = "FOX"

    @property
    def delay(self):
        return 0 if self.arm == "A0" else self.d

    @property
    def count(self):
        return 8 if self.mode == "smoke8" else SIZES[self.mode][0]

    @property
    def name(self):
        if self.arm == "A" and self.d == 0 and self.own:
            return "A0"
        return self.arm


def pair_group(exp):
    return GROUP.get(exp, exp)


def seed_group(exp):
    return SEEDS.get(exp, origin(exp))


def _choice(decisions, key, valid):
    if decisions.get(key) not in valid:
        raise ValueError(f"{key} decision missing or invalid")
    return decisions[key]


def _expand(exp, decisions):
    if exp in LOCAL_TECHNICAL:
        if decisions:
            raise ValueError("fixed WSL technical design requires no decisions")
        exp = origin(exp)
    if exp not in IDS:
        raise ValueError(f"unknown campaign {exp}")
    base = SEED_RANGES[seed_group(exp)][0]
    if exp == "F0-smoke":
        yield Cell("A", 6, "base", base, "smoke8", split="technical")
    elif exp == "F0-profile":
        for arm in ("A", "E-full", "E-matched", "Es", "Xp"):
            yield Cell(arm, 12, "arena", base, split="technical")
        yield Cell("A", 6, "base", base, split="technical")
        yield Cell("A", 12, "plat", base, split="technical")
    elif exp == "F0a":
        for d, own in product((0, 1, 2), (0, 1)):
            yield Cell("A", d, "arena", base, own=own)
    elif exp == "F0b":
        for d in (0, 1, 2):
            yield Cell("N2", d, "arena", base, selector="neutral2")
    elif exp == "F0c":
        for d in (0, 2, 6, 12):
            yield Cell("A", d, "plat", base)
    elif exp == "SIMTRAJ":
        for i, d in enumerate(D_TRAIN):
            for j, rival in enumerate(("base", "plat")):
                yield Cell("A", d, rival, base + 48*i + 24*j, "simtraj24", split="train")
                yield Cell("A", d, rival, base + 288 + 24*i + 12*j, "simtraj12", split="val")
    elif exp in {"F3a", "F3a-q", "F3a-amp"}:
        arms = {"F3a": ("A", "A0", "E-matched", "Ea", "Xp", "Xz"),
                "F3a-q": ("Xp", "Xq"), "F3a-amp": ("Xp", "A")}[exp]
        for i, d in enumerate((12, 12) if exp == "F3a-amp" else (2, 12)):
            for arm in arms:
                yield Cell(arm, d, "arena", base + 48*i)
    elif exp == "F4a":
        for arm, rival in product(("A", "C0", "CD2"), CONTROLS):
            yield Cell(arm, 2, rival, base)
    elif exp in {"F3b", "F3b-alt", "F3b-amp"}:
        wc = _choice(decisions, "W-cand", ("H", "L2-Z"))
        other = "H" if wc == "L2-Z" else "L2-Z"
        for i, d in enumerate((2, 12)):
            arms = {"F3b": ("A", "L0", "S", wc, "CQ-full", f"CD{d}"),
                    "F3b-alt": (other,), "F3b-amp": (wc, "CQ-full")}[exp]
            for arm, rival in product(arms, CONTROLS):
                yield Cell(arm, d, rival, base + 48*i)
    elif exp in ("F4b", "F4c", "F4d", "F4f-eval"):
        if exp == "F4d":
            arms = ("P", _choice(decisions, "W*", ("H", "L2-Z")))
        else:
            arms = {"F4b": ("CM", "CQ-pad", "CQ-full"), "F4c": ("CDAG", "CQ-full-DAG"),
                    "F4f-eval": ("R-fix", "R-orig")}[exp]
        for i, (d, rival) in enumerate(((2, "base"), (6, "base"), (12, "base"), (2, "arena"))):
            if exp == "F4f-eval" and d != 2:
                continue
            for arm in arms:
                yield Cell(arm, d, rival, base + 48*i)
            if exp == "F4b" and d in (6, 12):
                yield Cell(f"CD{d}", d, rival, base + 48*i)
    elif exp in ("F4c-collect", "F4d-collect"):
        for spec in decisions.get("collection", []):
            valid = ("P",) if exp == "F4d-collect" else ("CDAG", "CQ-full-DAG")
            if spec["arm"] not in valid or spec["d"] not in D_TRAIN or spec["rival"] not in ("base", "plat"):
                raise ValueError("invalid DAgger training cell")
            yield Cell(spec["arm"], spec["d"], spec["rival"], spec["seed0"], split="train")
    elif exp == "F4e":
        for seed in range(3):
            yield Cell("P", 12, "base", base + 96, world_seed=seed)
    elif exp == "F5-Y":
        for spec in decisions.get("yoshi_panel", []):
            d = spec["d"]
            if d not in (0, 1, 2, 4, 10, 12):
                raise ValueError("unknown Yoshi delay")
            if d in (0, 1) and spec["arm"] != "A":
                raise ValueError("Yoshi D0/D1 require the unadapted reference")
            if d in (4, 10) and (not spec.get("transfer") or spec["arm"] not in ("CM", "CQ-full", "S")):
                raise ValueError("Yoshi D4/D10 require explicit transfer")
            if spec["arm"] == "N2":
                raise ValueError("neutral2 is Fox only")
            for side in ("AB", "BA"):
                yield Cell(spec["arm"], d, spec["rival"], spec["seed0"], "B96p",
                           orientation=side, character="YOSHI")
    elif exp == "F5-N2":
        for selector in ("sample", "neutral2"):
            yield Cell(_choice(decisions, "W*", ("H", "L2-Z")), 2, "base", base, selector=selector)
    elif exp == "F6-2":
        if decisions.get("H2b") is not True:
            raise ValueError("H2b was not preregistered")
        for i, d in enumerate((12, 18), 1):
            for j, rival in enumerate(RESERVED):
                for side in ("AB", "BA"):
                    yield Cell("H-RND", d, rival, base + 48*(2*i + j), "B96p", orientation=side)
    else:
        w = _choice(decisions, "W*", ("H", "L2-Z"))
        c = _choice(decisions, "C*", ("CM", "CQ-pad", "CQ-full", "CQ-full-DAG"))
        if exp == "F5-1":
            for i, d in enumerate((3, 8, 18)):
                for arm, rival in product(("A", "S", "H", "L2-Z", c), CONTROLS):
                    yield Cell(arm, d, rival, base + 48*i)
        elif exp == "F5-2":
            for i, (d, rival) in enumerate(product((2, 12), ("base", "plat"))):
                for arm, seed in product((w, "S", c), range(3)):
                    yield Cell(arm, d, rival, base + 48*i, seed=seed, world_seed=seed)
        elif exp in ("F5-3", "F6-C"):
            rival = "gm" if exp == "F5-3" else "ditto_v4"
            for d, arm in product(range(19), ("A", c, w)):
                yield Cell(arm, d, rival, base + 48*d)
        elif exp == "F6-1":
            ci = _choice(decisions, "C_info", ("CQ-full", "CQ-full-DAG"))
            if type(decisions.get("H2b")) != bool:
                raise ValueError("declare H2b explicitly before F6")
            arms = ["A", "S", "H", "L2-Z", c] + ([ci] if ci != c else [])
            for i, d in enumerate((6, 12, 18, 18, 18)):
                for j, rival in enumerate(RESERVED):
                    for arm, side in product(arms if i < 3 else (w, c), ("AB", "BA")):
                        yield Cell(arm, d, rival, base + 48*(2*i + j), "B96p", orientation=side)
        elif exp == "F6-R":
            count = _choice(decisions, "n_seeds", (5, 6, 7))
            for i, (d, rival) in enumerate(product((12, 18), RESERVED)):
                for arm, seed in product((w, c), range(count)):
                    yield Cell(arm, d, rival, base + 48*i, seed=seed, world_seed=seed)
        else:
            raise ValueError(exp)


def design(exp, decisions=None):
    cells = list(_expand(exp, decisions or {}))
    if not cells or len(set(cells)) != len(cells):
        raise ValueError("missing or duplicate design cells")
    lo, hi = SEED_RANGES[seed_group(exp)]
    for cell in cells:
        if not lo <= cell.start <= cell.start + cell.count - 1 <= hi:
            raise ValueError("seed allocation outside campaign")
    if exp in COLLECTION:
        seeds = [i for c in cells for i in range(c.start, c.start + c.count)]
        if len(set(seeds)) != len(seeds):
            raise ValueError("collection reuses a seed")
    return cells
