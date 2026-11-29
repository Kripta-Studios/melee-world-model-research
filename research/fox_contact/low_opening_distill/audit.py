"""Audit replay support for own-policy low-percent opening distillation.

This deliberately uses only public manifest metadata.  It does not infer a
low-percent opening label from a terminal win, and it never reads opponent
controller inputs or model weights.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[3]
REPLAYS = ROOT / "research/fox_contact/game/replays"


def grouped(rows, key):
    out = []
    for value in sorted({r[key] for r in rows}, key=str):
        cell = [r for r in rows if r[key] == value]
        out.append({key: value, "n": len(cell), "wins": sum(r["won"] for r in cell)})
    return out


def main() -> None:
    rows, archive_errors = [], []
    for manifest_path in sorted(REPLAYS.rglob("manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        archive_path = manifest_path.parent / manifest["archive"]["file"]
        try:
            archive = ZipFile(archive_path)
        except Exception as exc:  # pragma: no cover - audit output records it
            archive_errors.append({"archive": str(archive_path.relative_to(ROOT)), "error": str(exc)})
            continue
        with archive:
            for game in manifest["games"]:
                replay = game["replay"]
                raw = archive.read(replay["member"])
                if sha256(raw).hexdigest() != replay["sha256"]:
                    archive_errors.append({"game": game["id"], "error": "sha256 mismatch"})
                rows.append({
                    "batch": manifest_path.parent.name,
                    "id": game["id"],
                    "arm": game.get("arm", ""),
                    "opponent": game["opponent"],
                    "stage": game["stage"],
                    "port": int(game["candidate_port"]),
                    "won": bool(game["won"]),
                })

    exact = defaultdict(lambda: Counter())
    for row in rows:
        key = (row["arm"], row["opponent"], row["stage"], row["port"])
        exact[key]["wins" if row["won"] else "losses"] += 1
    matched = [
        {"arm": k[0], "opponent": k[1], "stage": k[2], "port": k[3], **dict(v)}
        for k, v in sorted(exact.items()) if v["wins"] and v["losses"]
    ]
    result = {
        "schema": "fox_contact_low_opening_support_audit.v1",
        "scope": {
            "target": "first own opening while opponent percent < 70",
            "excluded": "offline_conversion high-percent gate and seeds 906000-907007",
            "evidence_level": "manifest terminal outcomes only; no opening-level labels",
        },
        "archive_integrity": {"games_checked": len(rows), "errors": archive_errors},
        "summary": {"games": len(rows), "wins": sum(r["won"] for r in rows),
                    "losses": sum(not r["won"] for r in rows), "exact_matched_cells": len(matched)},
        "by_opponent": grouped(rows, "opponent"),
        "by_stage": grouped(rows, "stage"),
        "by_port": grouped(rows, "port"),
        "by_arm": sorted(grouped(rows, "arm"), key=lambda x: (-x["n"], x["arm"])),
        "exact_cells_with_both_outcomes": matched,
        "decision": "INSUFFICIENT_FOR_DISTILLATION",
        "reason": (
            "Terminal outcomes do not identify whether the first low-percent opening converted, "
            "and wins are strongly concentrated by opponent and arm. A paired collector must log "
            "the selected own macro and opening/stock boundary before fitting a sequence policy."
        ),
    }
    out = Path(__file__).with_name("support_audit.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
