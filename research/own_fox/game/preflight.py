"""Verify a real own-Fox checkpoint and its complete physical decode domain."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    import numpy as np
    from meleebot.model import HEADS, load
    from meleebot.play import Policy, bench_speed

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--bench-decisions", type=int, default=300)
    ap.add_argument("--parent-checkpoint", type=Path)
    args = ap.parse_args()

    digest = sha256(args.checkpoint)
    manifest = json.loads(args.train_manifest.read_text())
    expected = (manifest.get("checkpoint_sha256") or
                manifest.get("artifacts", {}).get("checkpoint", {}).get("sha256"))
    if expected != digest:
        raise ValueError(f"checkpoint SHA-256 {digest} != training manifest {expected}")
    lineage = manifest.get("lineage", {})
    if manifest.get("random_init") is not True and lineage.get("random_init_origin") is not True:
        raise ValueError("training manifest must state random_init=true or lineage.random_init_origin=true")
    external = manifest.get("external_weights", lineage.get("external_weights"))
    if external not in (None, [], {}, False):
        raise ValueError(f"external weights are forbidden: {external!r}")

    model, ck = load(args.checkpoint, "cpu")
    manifest_step = manifest.get("training_step", manifest.get("step"))
    if manifest_step is not None and int(ck.get("step", -1)) != int(manifest_step):
        raise ValueError(f"checkpoint step {ck.get('step')} != manifest step {manifest_step}")
    parent_expected = (manifest.get("parent_checkpoint_sha256") or
                       lineage.get("parent_step5300_sha256"))
    parent = None
    if parent_expected:
        if args.parent_checkpoint is None:
            raise ValueError("continuation manifest requires --parent-checkpoint")
        parent_sha = sha256(args.parent_checkpoint)
        if parent_sha != parent_expected:
            raise ValueError(f"parent checkpoint SHA-256 {parent_sha} != {parent_expected}")
        parent = {"sha256": parent_sha, "step": load(args.parent_checkpoint, "cpu")[1].get("step")}
    cfg = model.config
    required = {"pos": "rope", "features": "v1", "context": 256}
    actual = {k: getattr(cfg, k) for k in required}
    if actual != required:
        raise ValueError(f"runtime config {actual} != {required}")
    if not (ck.get("ranks") or {}).get("UNKNOWN"):
        raise ValueError("checkpoint has no recorded UNKNOWN-rank training support")
    if tuple(HEADS) != ("shoulder", "cstick", "stick", "buttons"):
        raise ValueError(f"unexpected action ABI {HEADS}")

    # Exercise every discrete output class without constructing RawFrames.
    decoder = Policy.__new__(Policy)
    decoder.centers = model.stick_centers.detach().cpu().numpy()
    decoded = []
    for shoulder in range(3):
        for cstick in range(9):
            for stick in range(cfg.n_stick):
                for buttons in range(32):
                    c = decoder.to_controller({"shoulder": shoulder, "cstick": cstick,
                                               "stick": stick, "buttons": buttons})
                    values = (*c["main"], *c["c"], c["l"], c["r"])
                    if not all(math.isfinite(float(x)) and 0 <= float(x) <= 1 for x in values):
                        raise ValueError(f"invalid physical decode {c}")
                    allowed = {"BUTTON_A", "BUTTON_B", "BUTTON_X", "BUTTON_Z", "BUTTON_L"}
                    if not set(c["buttons"]) <= allowed:
                        raise ValueError(f"invalid button decode {c['buttons']}")
                    decoded.append(c)
    centers = model.stick_centers.detach().cpu().numpy()
    if not np.isfinite(centers).all() or (np.abs(centers) > 80).any():
        raise ValueError("stick centres are not finite values on the -80..80 game grid")

    speed = bench_speed(str(args.checkpoint), device="cpu", threads=args.threads,
                        n=args.bench_decisions)
    payload = {
        "schema": "own_fox_checkpoint_preflight.v1",
        "checkpoint": {"path": str(args.checkpoint.resolve()), "bytes": args.checkpoint.stat().st_size,
                       "sha256": digest},
        "training_manifest": {"path": str(args.train_manifest.resolve()),
                              "sha256": sha256(args.train_manifest)},
        "lineage": {"random_init_origin": True, "external_weights": external or [],
                    "parent": parent, "state_sha256_declared": manifest.get("state_sha256")},
        "config": vars(cfg),
        "step": ck.get("step"),
        "params": ck.get("params"),
        "ranks": ck.get("ranks"),
        "action_heads": list(HEADS),
        "physical_decodes_checked": len(decoded),
        "stick_centres": {"count": len(centers), "min": float(centers.min()),
                          "max": float(centers.max())},
        "cpu_threads": args.threads,
        "latency_ms": speed,
        "transport_smoke_required": True,
        "passed": True,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
