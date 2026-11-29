#!/usr/bin/env python3
import hashlib, json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    result = json.loads((HERE/"result.json").read_text())
    manifest = json.loads((HERE/"manifest.json").read_text())["pilot_v1"]
    for name, expected in manifest["artifacts"].items():
        actual = sha(HERE/name)
        assert actual == expected, (name, actual, expected)
    assert result["schema"] == "fox_contact_expert_iteration_pilot.v1"
    seeds = result["seeds"]
    dev = set(seeds["development"])
    diagnostics = [set(x) for x in seeds["cycle_diagnostics"]]
    final = set(seeds["untouched_final"])
    all_sets = [dev, *diagnostics, final]
    for i, left in enumerate(all_sets):
        for right in all_sets[i+1:]:
            assert left.isdisjoint(right)
    assert result["budget"]["native_steps_per_search"] == 128
    for cycle, expected_hash in zip(result["cycles"],
                                    (manifest["artifacts"]["snapshot_cycle1.pt"],
                                     manifest["artifacts"]["snapshot_cycle2.pt"])):
        assert cycle["snapshot_sha256"] == expected_hash
    for rows, expected_seeds in [
            *( (c["evaluation"], set(c["diagnostic_seeds"])) for c in result["cycles"] ),
            (result["final_evaluation"], final)]:
        counts = Counter((r["seed"], r["candidate_side"], r["mode"]) for r in rows)
        assert set(r["seed"] for r in rows) == expected_seeds
        assert all(counts[(seed, side, mode)] == 1
                   for seed in expected_seeds for side in (0, 1)
                   for mode in ("policy", "uniform", "guided"))
        for r in rows:
            assert r["terminal"] in ("stock", "game")
            if r["mode"] == "policy":
                assert r["native_steps"] == r["expansions"] == 0
            else:
                assert r["native_steps"] == r["expansions"] * 8
    isolated_manifest = json.loads((HERE/"manifest.json").read_text())["isolated_v2"]
    for name, expected in isolated_manifest["artifacts"].items():
        assert sha(HERE/name).lower() == expected.lower(), name
    isolated = json.loads((HERE/"isolated/result.json").read_text())
    assert isolated["schema"] == "fox_contact_expert_iteration_isolated.v1"
    groups = isolated["seeds"]
    flattened = [set(x) for x in groups["development_by_cycle"]]
    flattened += [set(x) for x in groups["diagnostic_by_cycle"]]
    flattened += [set(groups["untouched_final"])]
    for i, left in enumerate(flattened):
        for right in flattened[i+1:]:
            assert left.isdisjoint(right)
    final_rows = isolated["final_evaluation"]
    expected_final = set(groups["untouched_final"])
    assert len(expected_final) == 12
    counts = Counter((r["seed"], r["candidate_side"], r["mode"])
                     for r in final_rows)
    assert all(counts[(seed, side, mode)] == 1
               for seed in expected_final for side in (0, 1)
               for mode in ("initial_policy", "final_policy", "uniform", "guided"))
    for r in final_rows:
        if r["mode"] in ("initial_policy", "final_policy"):
            assert r["native_steps"] == r["expansions"] == 0
        else:
            assert r["native_steps"] == r["expansions"] * 8
    all_manifest = json.loads((HERE/"manifest.json").read_text())
    diagnostic = all_manifest["checkpoint_diagnostic"]
    assert sha(HERE/"checkpoint_result.json") == diagnostic["result"]
    assert sha(HERE/"check_checkpoint.py") == diagnostic["source"]
    receipt = json.loads((HERE/"checkpoint_result.json").read_text())
    assert receipt["raw_cursor_before"] == 200 and receipt["raw_cursor_after_search"] == 72
    assert receipt["ring_length"] == 256 and receipt["raw_pending_reset_after_search"] == [False]
    assert receipt["physical_root_exact_after_search"] and receipt["wrapper_next_step_exact"]
    v3_manifest = all_manifest["v3"]
    for name, expected in v3_manifest["sources"].items(): assert sha(HERE/name) == expected
    assert sha(HERE/"v3_native_trace.json") == v3_manifest["native_trace"]
    for name, expected in v3_manifest["artifacts"].items(): assert sha(HERE/name) == expected
    v3 = json.loads((HERE/"v3/result.json").read_text())
    assert v3["masked_macros"] == ["LEDGE_EXIT"] and len(v3["feature_names"]) == 22
    v3_sets = [set(x) for x in v3["seeds"]["development_by_cycle"]]
    v3_sets += [set(x) for x in v3["seeds"]["quality_by_cycle"]]
    v3_sets += [set(v3["seeds"]["final_direct"])]
    for i, left in enumerate(v3_sets):
        for right in v3_sets[i+1:]: assert left.isdisjoint(right)
    confirmation_manifest = all_manifest["v3_confirmation"]
    for name, expected in confirmation_manifest["artifacts"].items():
        assert sha(HERE/name) == expected
    confirm = json.loads((HERE/"v3_confirm/result.json").read_text())
    assert confirm["masked_macros"] == [] and len(confirm["cycles"]) == 4
    confirm_sets = [set(x) for x in confirm["seeds"]["development_by_cycle"]]
    confirm_sets += [set(x) for x in confirm["seeds"]["quality_by_cycle"]]
    confirm_sets += [set(confirm["seeds"]["final_quality"]),set(confirm["seeds"]["final_direct"])]
    corrected = [json.loads((HERE/name).read_text()) for name in
                 ("v3_confirm/quality_confirmation.json","v3_confirm/quality_close.json")]
    confirm_sets += [set(x["seeds"]) for x in corrected]
    for i,left in enumerate(confirm_sets):
        for right in confirm_sets[i+1:]: assert left.isdisjoint(right)
    assert len(corrected[0]["rows"]) == len(corrected[1]["rows"]) == 48
    print("PASS: hashes, disjoint seeds, paired modes/sides, snapshots, budgets")


if __name__ == "__main__":
    main()
