"""Verify the frozen T-F1-04 models, readouts and paired panels before reuse."""
from pathlib import Path
import os

from dwm.data import leak, mirror
from dwm.eval import field_scores, matrix_probes, probes
from dwm.registry import access
from dwm.registry.records import sha, file_sha
from dwm.train import matrix_source, recipes


RUNS = "c276318df9ffe05e582af8010bc4f4db0d15f0f3f06cd4e9a34f29f875ca7e74"
PROBES = "673c29d95f85bd663adb17686d5a51b0e48d90b1a3347f987c4cf95de9c6e4b5"
HEADS = "79d2567dffa79710edc0d8e55bceb0d5b9f7aee79bf820676f02bdf308a5e7cd"
GAMES = "620221674da21405a13717076cec14bb8d6dd4ad37ace96312f9eeebc832756a"


def checked(runs):
    """The readout evidence is immutable even as downstream code evolves."""
    access.check_phase("F1")
    if not access.done("T-F1-04"):
        raise ValueError("the readout matrix is not complete")
    for split in ("rpar_train", "val_a"):
        access.require(split, phase="F1")
    exp = Path(os.environ["DWM_EXP"]) / "F1"
    m = matrix_probes.load_manifest(runs)
    cfg = matrix_probes.protocol()
    g = exp / "probes.by_game.npz"
    if (sha(m) != RUNS or g.is_symlink() or file_sha(g) != GAMES or
            any((exp / name).is_symlink() or file_sha(exp / name) != digest for name, digest in
                (("probes.json", PROBES), ("probes.readouts.json", HEADS)))):
        raise ValueError("expected the registered F1-3 evidence")
    h = matrix_source.sealed(exp / "probes.readouts.json")
    ctx = h["context"]
    if (ctx["manifest_sha256"] != RUNS or ctx["config_sha256"] != sha(cfg)
            or len(h["heads"]) != 72 or ctx["schema"] != "dwm-readout-binding/1"):
        raise ValueError("readout binding mismatch")
    d = matrix_source.sealed(exp / "probes.json")
    if (d["schema"] != "dwm-matrix-probes/1" or d["phase"] != "F1" or d["selection"] is not None
            or d["runs_sha256"] != RUNS or d["design"] != cfg or d["design_sha256"] != sha(cfg)
            or d["readouts"] != dict(file="probes.readouts.json", sha256=HEADS)
            or d["by_game"] != dict(file=g.name, sha256=GAMES, unit="game", axes=["game", "perspective"])
            or d["replicates"] != 10000 or tuple(d["fields"]) != field_scores.FIELDS
            or set(d["models"]) != set(m["runs"]) | {"l0_s1", "rnd_l0_s0"}
            or ctx["model_sha256"] != {k: v["encoder_sha256"] for k, v in d["models"].items()}):
        raise ValueError("T-F1-04 identity mismatch")
    ref = recipes.parse(exp / "probes_l0.json")
    catalog = leak.Catalog()
    stats = probes.read_stats("rpar_train", catalog.selection("rpar_train"))
    if (m["inputs"]["stats_sha256"] != probes.RPAR_SHA or sha(stats["vocab"]) != d["label_vocab_sha256"]
            or ref["design_sha256"] != cfg["execution"]["design_sha256"]):
        raise ValueError("reference vocabulary or protocol changed")
    for label, split, limit, key in (("train", "rpar_train", None, "train"), ("validation", "val_a", 128, "val")):
        with mirror.load(split, catalog=catalog, limit=limit) as panel:
            if key == "train":
                leak.compare_train_key(stats, panel.games)
            _, meta = probes.fixed_anchors(panel, cfg)
            if (meta != d[label] or meta != ref[label] or meta["anchor_manifest_sha256"] != ctx[key]
                    or meta["games"] != (limit or 512) or meta["observations"] != (limit or 512)*32
                    or m["inputs"][key] != panel.inputs):
                raise ValueError("panel does not reproduce the frozen probe identities")
    if set(d["train"]["game_sha1"]) & set(d["validation"]["game_sha1"]):
        raise ValueError("train/validation overlap")
    return m, d, h, catalog, stats
