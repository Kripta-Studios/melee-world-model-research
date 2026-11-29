#!/usr/bin/env python3
import hashlib, json
from collections import Counter, defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((HERE/"result.json").read_text())
assert r["gate"]=={"dolphin":"NO-GO","pass":False}
assert r["collection"]["roots"]=={"evaluation":480,"fit":480}
assert r["collection"]["identity_failures"]==0
assert r["collection"]["evaluation_outcomes"]=={"no_event":1914,"received_first":6}
assert r["collection"]["eligible_evaluation_roots"]==6
assert abs(r["collection"]["coverage"]-.0125)<1e-15
assert r["hashes"]["checkpoint"]=="d9d54a8701d5a7300ac9aad679e2b8a7e2f2fea23da208abdf40d87509629a88"
assert r["hashes"]["prereg"]=="84762daacf141db890c701685dd30ebb608be668dc24650138f81db22d37dacf"
assert r["hashes"]["code"]==sha(HERE/"run.py")
eligible=Counter(int(x["root_id"].split(":")[0]) for x in r["selection_detail"])
assert eligible==Counter({6226112901:3,6226112903:3})
d=json.loads((HERE/"reactive_dataset.json").read_text()); rows=d["rows"]
assert d["summary"]=={"identity_failures":0,"outcomes":{"no_event":1152,"own_first":432,"received_first":448,"tie":16},"roots":256,"rows":2048}
assert {x["seed"] for x in rows if x["split"]=="fit"}.isdisjoint({x["seed"] for x in rows if x["split"]=="evaluation"})
per=defaultdict(Counter)
for x in rows:
    assert x["root_roundtrip_exact"]
    per[(x["split"],x["seed"])][x["outcome"]]+=1
assert len(per)==16 and all(v==Counter(no_event=72,received_first=28,own_first=27,tie=1) for v in per.values())
assert sha(HERE/"reactive_dataset.json")=="55729664cd96354ff809222c7f02332a4afe47cac99673d4ccb161bcaeb211c5"
latent=json.loads((HERE/"latent"/"result.json").read_text())
assert latent["release"]["archive_sha256"]=="4dd90b2d06ab43c346111049b9acad93a4b2b22051030913b201b0476045eeff"
assert latent["counts"]["decisive_eval"]==266 and latent["counts"]["decisive_fit"]==556
assert abs(latent["metrics"]["dynamic_minus_no_dynamics_auc"]-(-0.03561643835616435))<1e-15
print("PASS")
