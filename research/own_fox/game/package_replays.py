"""Build and verify the public, deterministic Own-Fox scored replay bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic(path: Path, expected: dict) -> None:
    import peppi_py
    game = peppi_py.read_slippi(str(path))
    if not game.end or game.end.method.name not in {"GAME", "TIME"} or game.end.lras_initiator is not None:
        raise ValueError(f"{path}: incomplete/ineligible Game End")
    if len(game.start.players) != 2 or not all(int(p.character) == 2 for p in game.start.players):
        raise ValueError(f"{path}: expected Fox vs Fox")
    if any(p.name_tag or p.netplay.name or p.netplay.code or p.netplay.suid for p in game.start.players):
        raise ValueError(f"{path}: player identity present")
    if any(p.get("names", {}) for p in game.metadata.get("players", {}).values()):
        raise ValueError(f"{path}: metadata identity present")
    stocks = {str(i): int(x.leader.post.stocks[-1]) for i, x in enumerate(game.frames.ports, 1)}
    if stocks != expected["last_postframe_stocks"]:
        raise ValueError(f"{path}: final stocks differ")


def verify(bundle: Path, manifest: dict) -> None:
    if sha(bundle) != manifest["archive"]["sha256"] or bundle.stat().st_size != manifest["archive"]["bytes"]:
        raise ValueError("archive hash/size differs")
    expected = {x["member"]: x for x in manifest["games"]}
    with zipfile.ZipFile(bundle) as zf, tempfile.TemporaryDirectory() as tmp:
        if set(zf.namelist()) != set(expected) or len(zf.namelist()) != len(set(zf.namelist())):
            raise ValueError("archive member set differs")
        for name, item in expected.items():
            if PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts:
                raise ValueError("unsafe member")
            raw = zf.read(name)
            if len(raw) != item["bytes"] or hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError(f"{name}: bytes differ")
            path = Path(tmp) / Path(name).name
            path.write_bytes(raw)
            semantic(path, item)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step1000-root", type=Path, required=True)
    ap.add_argument("--step1000-manifest", type=Path, required=True)
    ap.add_argument("--step5300-root", type=Path, required=True)
    ap.add_argument("--step5300-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle = args.out_dir / "own_fox_scored_replays.zip"
    if bundle.exists():
        raise ValueError(f"refusing to overwrite {bundle}")
    items = []
    for label, root, mp in (("step1000", args.step1000_root, args.step1000_manifest),
                            ("step5300", args.step5300_root, args.step5300_manifest)):
        manifest = json.loads(mp.read_text())
        for game in manifest["games"]:
            source = root / game["replay"]["path"]
            if sha(source) != game["replay"]["sha256"]:
                raise ValueError(f"{source}: source hash differs")
            semantic(source, game)
            items.append((f"{label}/{game['cell']}.slp", source, game, label))
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for member, source, _, _ in sorted(items):
            info = zipfile.ZipInfo(member, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, source.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    payload = {
        "schema": "own_fox_scored_replays.v1",
        "scope": "bot-vs-bot/CPU replays only; no ISO, weights, logs or player identifiers",
        "archive": {"file": bundle.name, "bytes": bundle.stat().st_size, "sha256": sha(bundle)},
        "source_manifests": {
            "step1000": {"file": args.step1000_manifest.name, "sha256": sha(args.step1000_manifest)},
            "step5300": {"file": args.step5300_manifest.name, "sha256": sha(args.step5300_manifest)},
        },
        "games": [{"id": f"{label}:{g['cell']}", "member": member, "bytes": src.stat().st_size,
                   "sha256": sha(src), "checkpoint_sha256": g["effective_checkpoint"]["sha256"],
                   "opponent": g["opponent"], "stage": g["stage"],
                   "candidate_port": g["candidate_port"], "score": g["score"],
                   "last_postframe_stocks": g["last_postframe_stocks"],
                   "privacy_audit": "empty player identity fields"}
                  for member, src, g, label in sorted(items)],
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    verify(bundle, payload)
    print(json.dumps({"games": len(items), "archive": payload["archive"], "semantic": "PASS"}, sort_keys=True))


if __name__ == "__main__":
    main()
