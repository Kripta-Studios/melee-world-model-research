#!/usr/bin/env python3
"""Recompute the published decoding summary without Torch."""
import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED_RESULT = "40084388a75ab0fa1a5e16d6cb1bdc9bc8b106e9c66826206b73d636c3b9b9e2"
EXPECTED_CHECKPOINT = "d9d54a8701d5a7300ac9aad679e2b8a7e2f2fea23da208abdf40d87509629a88"


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((HERE / "manifest.json").read_text())
    for name, item in manifest["files"].items():
        f = HERE / name
        assert f.stat().st_size == item["bytes"] and sha(f) == item["sha256"], name
    checkpoint = HERE.parents[1] / "own_fox" / "train" / "weights" / "step25300.pt"
    assert checkpoint.stat().st_size == manifest["checkpoint"]["bytes"]
    assert sha(checkpoint) == manifest["checkpoint"]["sha256"]
    path = HERE / "result.json"; assert sha(path) == EXPECTED_RESULT
    x = json.loads(path.read_text()); assert x["checkpoint"]["sha256"] == EXPECTED_CHECKPOINT
    assert len(x["runs"]) == 48 and len(x["pairs"]) == 36
    keys = {(r["seed"], r["candidate_side"], r["arm"]) for r in x["runs"]}
    assert len(keys) == 48
    expected = {"top_p": (6, 2, 4, .25), "change_ranked": (7, 2, 3, 7/12),
                "contact_buffer": (4, 5, 3, 0)}
    out = {}
    for arm, target in expected.items():
        d = [p["stock_delta_vs_baseline"] for p in x["pairs"] if p["arm"] == arm]
        got = (sum(v > 0 for v in d), sum(v == 0 for v in d), sum(v < 0 for v in d), sum(d)/len(d))
        assert all(abs(a-b) < 1e-12 for a, b in zip(got, target)), (arm, got)
        out[arm] = {"better_equal_worse": list(got[:3]), "mean_stock_delta": got[3]}
    summaries = x["summary"]
    assert summaries["baseline"]["contact_cells"] == 6
    assert summaries["top_p"]["contact_cells"] == 3
    assert summaries["change_ranked"]["contact_cells"] == 0
    assert summaries["contact_buffer"]["contact_cells"] == 0
    assert summaries["contact_buffer"]["first_hit_candidate"] == 0
    assert summaries["baseline"]["losses"] == 2
    assert summaries["top_p"]["losses"] == summaries["change_ranked"]["losses"] == 1
    assert summaries["contact_buffer"]["losses"] == 6
    print(json.dumps({"status": "PASS", "result_sha256": sha(path), "paired": out}, sort_keys=True))


if __name__ == "__main__": main()
