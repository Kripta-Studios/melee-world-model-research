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

# Frozen before any later replay ingestion.  Paths are relative to REPLAYS and
# the digest covers the manifest bytes, not merely its game rows.
MANIFESTS = {
    "base_contested_replica/manifest.json": "5c6369e3d551e106a22e857891308174d6113940ce9f6ee3f6213db4f8143b25",
    "base_replica_student_fd_p2/manifest.json": "ee19e7eb9a2808519a63fd7cae9c1a9334b7a8f5569bfd7b5df6e7c1486d0faf",
    "development_01/manifest.json": "49f5d4583f4ad75122c9b0f97f0aca9f37e1e2ad7461e28482fea2041792b2e7",
    "duelist_arena_p1/manifest.json": "f38ab72a548eaeb5ff2ee2b6385991572f0d82541508949d067d826c58fb2555",
    "duelist_base/manifest.json": "afea661388cf906043078995942491fa04a49c0619c78a0d7fc4410f6ab80fcd",
    "duelist_cpu9_4/manifest.json": "0ce2f7cf2e19215548f5a408cc307fa48d997f5fdfbf249c0560d1bb505a5f74",
    "duelist_guard_ab/manifest.json": "1111c64f8d0bf5a72dcfd3d61d3a2dfd9af0e2ab20fe1a9ffbe8f81c9317f88f",
    "duelist_v4_bf/manifest.json": "46a18e3b87f786fcb6e7c27a9257e6707b90b60b755c9d99c320e98388f14ee8",
    "duelist_v5_v6/manifest.json": "eea33ddd30f3e6003cdad74574cb20f3e7224b040c6b40c55797ffe3779397be",
    "duelist_v6_base/manifest.json": "ce1ada3cdeff2e32a8bb6ecf3f959bd21af3d73ea8dd9ae481034973e43c161d",
    "entry_v3_arena/manifest.json": "139230d0fce24b8a33d3ecacffe73787bf5f5564c8effd23cc36a5372a778415",
    "fixed_nair_bf_control/manifest.json": "425edbe3593d4bd4fd151c7ed02a657e76dcda8133cc897d8ac1377d7ea8d249",
    "human_conditional_3/manifest.json": "b04964469cc9ab68ea435545727e6e736b08842e8e43202c052caf23b13ccd76",
    "macro_base_control/manifest.json": "894c4fa10f4745704fe65d19637c809a7b578ce5ae767548e9c43d1b827b1997",
    "macro_base_getup/manifest.json": "95b3015c2d1cc07e8afa2848a6538c5c95cf4ef82325c8570054cd96a0bc9f05",
    "macro_base_getup_bf_p2/manifest.json": "1cc9abb4f40ad400afdd06cbbbeb712a24415c23e0d37f5d3404e69945847888",
    "macro_base_getup_fd_p1/manifest.json": "8d20795fb5e86c4653479e64f0ffe2b2aeb1d2f6fe6a3fdbcc4246d79a33ceda",
    "macro_base_learned/manifest.json": "d4944e102d71f37a3a9ab4a8ec26889192968a3683fa3232832533ccdcd6ab86",
    "predicate_base_fd/manifest.json": "59f54db82f93d985334ac5dd14177dea5b066d811dcb75c0073b1c582a9d3b46",
    "predicate_cpu9_bf/manifest.json": "46b76a125a9bcbda181470e908c9a753cf339c906d88a95ce92400a0eb37b0e5",
    "predicate_cpu9_fd/manifest.json": "057361de4f9a9166e687cd99c3161b8efd7bc126e42dd1903608db6ec7cd923e",
    "selector_v4/manifest.json": "a8d33c86db70debac6635a3e1ae55540e76df2f11a007b679a2f4f3266972604",
    "selector_v5/manifest.json": "97c8ecb225341871a9f8cd54963c21fd1c99c84a4f0a486e31f74badaa27900b",
    "student_v3_fd/manifest.json": "5d574afd09f610b00104cbcc334e0e57669e02100f5a3cc8341889e5b8f4093c",
    "student_v4_base/manifest.json": "40b9eb8237206b5fc666750556bc144b85afec8070aff4c5b99fce9807572d2d",
    "student_v4_first_win/manifest.json": "1a24c75ed47916ad654967e77745a0e50f23ebb92dd38f511cd9e36b803cd64e",
    "student_v5_base/manifest.json": "a1bfd2befbce3c3364834162405b4fd7ac67b129fca0e452824aadedbc9b595b",
    "student_v7_base/manifest.json": "68aedadf27deb5d310f20264f3c20769eb0cd4881cd01f25fe63170d786480e0",
    "students_and_contact_02/manifest.json": "ea6f71e9591d2cf2f244332003d23c667e937a86fae779806cc8bd4d40ae0ef2",
}


def grouped(rows, key):
    out = []
    for value in sorted({r[key] for r in rows}, key=str):
        cell = [r for r in rows if r[key] == value]
        out.append({key: value, "n": len(cell), "wins": sum(r["won"] for r in cell)})
    return out


def main() -> None:
    rows, archive_errors = [], []
    manifest_inventory = []
    for rel, expected_manifest_sha in MANIFESTS.items():
        manifest_path = REPLAYS / rel
        manifest_bytes = manifest_path.read_bytes()
        actual_manifest_sha = sha256(manifest_bytes).hexdigest()
        if actual_manifest_sha != expected_manifest_sha:
            raise ValueError(f"frozen manifest changed: {rel}: {actual_manifest_sha}")
        manifest_inventory.append({"path": rel, "sha256": actual_manifest_sha})
        manifest = json.loads(manifest_bytes)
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
                    "replay_sha256": replay["sha256"],
                })

    exact = defaultdict(lambda: Counter())
    for row in rows:
        key = (row["arm"], row["opponent"], row["stage"], row["port"])
        exact[key]["wins" if row["won"] else "losses"] += 1
    matched = [
        {"arm": k[0], "opponent": k[1], "stage": k[2], "port": k[3], **dict(v)}
        for k, v in sorted(exact.items()) if v["wins"] and v["losses"]
    ]
    by_replay = defaultdict(list)
    for row in rows:
        by_replay[row["replay_sha256"]].append(row)
    inconsistent = [
        {"replay_sha256": digest, "outcomes": sorted({r["won"] for r in entries})}
        for digest, entries in by_replay.items() if len({r["won"] for r in entries}) != 1
    ]
    unique_rows = [entries[0] for entries in by_replay.values()]
    duplicates = [
        {"replay_sha256": digest,
         "entries": [{"batch": r["batch"], "id": r["id"], "won": r["won"]} for r in entries]}
        for digest, entries in sorted(by_replay.items()) if len(entries) > 1
    ]
    result = {
        "schema": "fox_contact_low_opening_support_audit.v1",
        "scope": {
            "target": "first own opening while opponent percent < 70",
            "excluded": "offline_conversion high-percent gate and seeds 906000-907007",
            "evidence_level": "manifest terminal outcomes only; no opening-level labels",
        },
        "frozen_manifests": {"count": len(MANIFESTS), "items": manifest_inventory},
        "archive_integrity": {"entries_checked": len(rows), "errors": archive_errors},
        "summary": {
            "manifest_entries": len(rows), "entry_wins": sum(r["won"] for r in rows),
            "entry_losses": sum(not r["won"] for r in rows),
            "unique_replays": len(unique_rows), "unique_wins": sum(r["won"] for r in unique_rows),
            "unique_losses": sum(not r["won"] for r in unique_rows),
            "duplicate_entries": len(rows) - len(unique_rows),
            "inconsistent_duplicate_outcomes": len(inconsistent),
            "exact_matched_cells": len(matched),
        },
        "duplicate_replays": duplicates,
        "inconsistent_duplicate_outcomes": inconsistent,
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
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
