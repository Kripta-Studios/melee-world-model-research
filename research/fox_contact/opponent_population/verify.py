#!/usr/bin/env python3
import hashlib,json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def main():
    d=json.loads((HERE/"design.json").read_text())
    assert d["status"]=="not_executed" and d["evidence"] is None and not d["dolphin_eligible"]
    assert hashlib.sha256((HERE/"train.py").read_bytes()).hexdigest()==d["source_sha256"]
    sets=[set(v) for v in d["planned_seeds_unopened"].values()]
    for i,left in enumerate(sets):
        for right in sets[i+1:]:assert left.isdisjoint(right)
    assert not (HERE/"result.json").exists()
    print("PASS: unexecuted design, source hash, unopened disjoint plan, no result")
if __name__=="__main__":main()
