"""Independent post-run invariants and arithmetic audit (not used by analyze.py)."""
from collections import Counter, defaultdict
import hashlib, json, math, statistics
from pathlib import Path

root = Path(__file__).parent
expected = [(1, 16200, True), (2, 16200, False), (3, 16248, True), (4, 16248, False)]
candidate = "faynt:10M-Arena,neutral2=1/FOX"
control = "faynt:10M-Arena/FOX"
pairs = defaultdict(list)
raw_hashes = {}
for batch, start, cand_a in expected:
    path = root / f"batch_{batch}" / "results.jsonl"
    blob = path.read_bytes()
    raw_hashes[str(batch)] = hashlib.sha256(blob).hexdigest()
    rows = [json.loads(line) for line in blob.splitlines()]
    assert len(rows) == 48 and {r["seed"] for r in rows} == set(range(start, start + 48))
    specs = (candidate, control) if cand_a else (control, candidate)
    assert all((r["a"], r["b"]) == specs and r["sim"] and r["ucf"] for r in rows)
    cells = Counter((r["stage"], r["a_port"] if cand_a else 3-r["a_port"]) for r in rows)
    assert set(cells.values()) == {12} and len(cells) == 4
    for r in rows:
        pairs[r["seed"]].append(r["score"] if cand_a else 1-r["score"])
assert set(pairs) == set(range(16200, 16296)) and all(len(v) == 2 for v in pairs.values())
scores = [sum(pairs[s])/2 for s in sorted(pairs)]
mean = statistics.mean(scores); sd = statistics.stdev(scores)
lower = mean - 1.661052 * sd / math.sqrt(96)
summary = json.loads((root / "summary.json").read_text())
assert abs(summary["primary"]["mean_pair_score"] - mean) < 1e-15
assert abs(summary["primary"]["lower_95_one_sided"] - lower) < 1e-15
assert summary["primary"]["pass"] == (lower > .5)
print(json.dumps({"status": "PASS", "raw_sha256": raw_hashes, "rows": 192,
                  "seed_clusters": 96, "mean_pair_score": mean,
                  "lower_95_one_sided": lower, "criterion_pass": lower > .5}, indent=2))
