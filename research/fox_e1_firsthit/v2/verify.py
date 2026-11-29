#!/usr/bin/env python3
import hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((H/"result.json").read_text());x=np.load(H/"dataset.npz",allow_pickle=False)
assert r["roots"]==512 and r["candidate_rows"]==2048 and r["identity_failures"]==0
assert r["coverage_roots_per_seed"]=={str(s):64 for s in (652611201,652611202,652611203,652611204,652611301,652611302,652611303,652611304)}
assert x["history_slots"].shape==(512,16,2) and x["history_actions"].shape==(512,16,2)
assert x["candidate_plans"].shape==(512,4,4,2)
assert x["history_actions"].dtype.names==("buttons","main_x","main_y","c_x","c_y","l","r")
required={"pos_x","pos_y","percent","stocks","action_id","action_frame","facing","on_ground","jumps_left","speed_air_x_self","speed_ground_x_self","speed_x_attack","speed_y_self","speed_y_attack","hitlag","hitstun","shield_hp","hurtbox_state"}
assert required<=set(x["history_slots"].dtype.names)
hist=[z.tobytes() for z in x["history_slots"]];fit={v for v,s in zip(hist,x["seed"]) if s<652611300};ev={v for v,s in zip(hist,x["seed"]) if s>=652611300}
assert len(set(hist))==512 and len(fit)==len(ev)==256 and not fit&ev
assert all(len({f.tobytes() for f in w})>1 for w in x["history_slots"])
rows=[json.loads(q) for q in (H/"rows.jsonl").read_text().splitlines()]
assert len(rows)==2048 and Counter(q["outcome"] for q in rows)==Counter(no_event=915,own_first=552,received_first=537,tie=44)
assert all(q["root_index"]==i//4 and q["candidate_id"]==i%4 for i,q in enumerate(rows))
assert r["hashes"]["code"]==sha(H/"generate.py") and r["hashes"]["protocol"]==sha(H/"protocol.json")
assert sha(H/"dataset.npz")=="681630a839620d27b37e24051a08d099e1b1a469035e533e678aa553c17709e0"
assert sha(H/"rows.jsonl")=="aac2dacb1ac63ef9c8a1cfc7efaab859448b83c120c588c5d535d02ba3461572"
print("PASS")
