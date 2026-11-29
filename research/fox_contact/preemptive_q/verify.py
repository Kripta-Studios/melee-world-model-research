#!/usr/bin/env python3
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;F=H/"final"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads((F/"manifest.json").read_text());t=json.loads((F/"train.json").read_text());e=json.loads((F/"evaluation.json").read_text());p=json.loads((F/"policy.json").read_text())
assert not set(m["training_seeds"])&set(m["evaluation_seeds"])
assert m["artifact_sha256"]=={"train.json":sha(F/"train.json"),"evaluation.json":sha(F/"evaluation.json")}
assert m["code_sha256"]=={"train.py":sha(H/"train.py"),"evaluate.py":sha(H/"evaluate.py")}
assert t["features"]==p["features"] and t["weights"]==p["weights"]
assert e["decision"]=="NO_GO" and e["candidate"]["opportunities"]<10
assert e["candidate"]["interruptions"]==e["control"]["interruptions"]==0
for row in t["rows"]+e["rows"]:
 assert not ({"opponent_action","opponent_controller","rival_action","rival_controller"}&set(row))
assert sum(r["opportunities"] for r in t["rows"])==35
print("PASS: causal pre-contact selector artifacts")
