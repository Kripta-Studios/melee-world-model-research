from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import zipfile

import pytest

import package_faynt32 as package


def test_deterministic_zip_has_fixed_order_and_metadata(tmp_path: Path) -> None:
    first = tmp_path / "first.slp"
    second = tmp_path / "second.slp"
    first.write_bytes(b"first replay" * 100)
    second.write_bytes(b"second replay" * 100)
    rows = [
        ({"id": "game_b", "member": "faynt32/game_b.slp"}, second),
        ({"id": "game_a", "member": "faynt32/game_a.slp"}, first),
    ]
    one = tmp_path / "one.zip"
    two = tmp_path / "two.zip"
    package.write_deterministic_zip(one, rows)
    package.write_deterministic_zip(two, list(reversed(rows)))

    assert hashlib.sha256(one.read_bytes()).digest() == hashlib.sha256(two.read_bytes()).digest()
    with zipfile.ZipFile(one) as bundle:
        assert bundle.namelist() == ["faynt32/game_a.slp", "faynt32/game_b.slp"]
        for info in bundle.infolist():
            assert info.date_time == package.ZIP_TIME
            assert info.create_system == 3
            assert info.external_attr >> 16 == 0o100644


def test_safe_source_rejects_escape(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsafe replay path"):
        package.safe_source(tmp_path, "../private.slp")


@pytest.mark.parametrize(("winner", "candidate", "score"), [
    (1, 1, 1.0),
    (2, 1, 0.0),
    (None, 1, 0.5),
])
def test_score_includes_draw(winner: int | None, candidate: int, score: float) -> None:
    assert package.expected_score(winner, candidate) == score


def test_postframe_tiebreak_and_draw() -> None:
    assert package.postframe_winner({"1": 2, "2": 2}, {"1": 40.0, "2": 80.0}) == 1
    assert package.postframe_winner({"1": 2, "2": 2}, {"1": 40.0, "2": 40.0}) is None


def test_external_source_manifest_does_not_publish_local_path(tmp_path: Path) -> None:
    public_dir = tmp_path / "repo" / "replays"
    public_dir.mkdir(parents=True)
    external = tmp_path / "campaign" / "manifest.next.json"
    external.parent.mkdir()
    external.write_text("{}")
    assert package.relative_manifest_path(external, public_dir) is None


def test_partial_campaign_writes_nothing(tmp_path: Path, monkeypatch) -> None:
    campaign = tmp_path / "campaign" / "manifest.next.json"
    campaign.parent.mkdir()
    campaign.write_text(json.dumps({"schema": "fox_faynt32_test", "games": []}))
    public = tmp_path / "public" / "manifest.json"
    public.parent.mkdir()
    original = b'{"archives": [], "games": []}\n'
    public.write_bytes(original)
    monkeypatch.setattr(sys, "argv", [
        "package_faynt32.py",
        "--campaign-root", str(campaign.parent),
        "--campaign-manifest", str(campaign),
        "--public-manifest", str(public),
    ])

    with pytest.raises(ValueError, match="expected 32 assigned rows"):
        package.main()
    assert public.read_bytes() == original
    assert not (public.parent / package.ARCHIVE_NAME).exists()


def test_partition_keeps_32_assignments_and_excludes_failures() -> None:
    assigned = [{
        "id": f"g{i:02d}",
        "stage": "BATTLEFIELD",
        "candidate_port": 1,
        "status": "eligible_complete" if i < 30 else "technical_failure",
        "score": 1.0 if i < 30 else None,
        "exclusion_reason": None if i < 30 else "external timeout",
        "artifacts": ({
            "partial_replay": {
                "path": f"games/g{i:02d}/partial.slp",
                "bytes": 100 + i,
                "sha256": f"{i:064x}",
            }
        } if i >= 30 else {}),
    } for i in range(32)]
    campaign = {
        "assigned_rows": assigned,
        "games": [{"id": f"g{i:02d}", "stage": "BATTLEFIELD",
                   "candidate_port": 1, "score": 1.0} for i in range(30)],
        "exclusions": [
            {"id": "g30", "attempt": 1, "reason": "external timeout"},
            {"id": "g31", "attempt": 1, "reason": "external timeout"},
        ],
        "aggregate": {
            "assigned": 32,
            "eligible": 30,
            "technical_failures": 2,
            "local_top1_gate": False,
        },
    }
    rows, games, exclusions = package.campaign_partition(campaign)
    public = package.public_exclusions(rows, exclusions)

    assert len(games) == 30
    assert [row["id"] for row in public] == ["g30", "g31"]
    assert public[0]["score"] is None
    assert public[0]["replay_artifacts_not_packaged"] == [{
        "source_name": "partial.slp",
        "bytes": 130,
        "sha256": f"{30:064x}",
    }]


def test_partition_rejects_missing_exclusion() -> None:
    assigned = [{
        "id": f"g{i:02d}",
        "stage": "BATTLEFIELD",
        "candidate_port": 1,
        "status": "eligible_complete" if i < 31 else "technical_failure",
        "score": 1.0 if i < 31 else None,
    } for i in range(32)]
    campaign = {
        "assigned_rows": assigned,
        "games": [{"id": f"g{i:02d}", "stage": "BATTLEFIELD",
                   "candidate_port": 1, "score": 1.0} for i in range(31)],
        "exclusions": [],
        "aggregate": {
            "assigned": 32,
            "eligible": 31,
            "technical_failures": 1,
            "local_top1_gate": False,
        },
    }
    with pytest.raises(ValueError, match="exclusions do not enumerate"):
        package.campaign_partition(campaign)


def test_excluded_partial_hash_is_verified_but_not_packaged(tmp_path: Path) -> None:
    partial = tmp_path / "games" / "g31" / "partial.slp"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"incomplete slippi bytes")
    artifact = {
        "path": "games/g31/partial.slp",
        "bytes": partial.stat().st_size,
        "sha256": hashlib.sha256(partial.read_bytes()).hexdigest(),
    }
    assigned = [{"id": "g31", "artifacts": {"partial": artifact}}]
    exclusions = [{"id": "g31", "attempt": 1, "reason": "external timeout"}]

    package.verify_excluded_artifacts(assigned, exclusions, tmp_path)
    partial.write_bytes(b"changed")
    with pytest.raises(ValueError, match="size differs"):
        package.verify_excluded_artifacts(assigned, exclusions, tmp_path)
