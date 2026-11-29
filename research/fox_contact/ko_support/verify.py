#!/usr/bin/env python3
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(); p.add_argument("--root",type=Path,required=True); p.add_argument("--out",type=Path,required=True); a=p.parse_args()
 r=json.loads((a.root/"result.json").read_text()); q=json.loads((a.root/"report.json").read_text())
 assert r["summary"]=={"fraction_ko_possible_240":1/6,"hit_confirmed_ko_roots_240":1,"ko_possible_180":0,"ko_possible_240":1,"natural_roots":6,"requested_roots":6}
 assert q["by_variant"]["10M-Base"]["ko_possible_240"]==1 and q["by_variant"]["10M-Arena"]["ko_possible_240"]==0
 groups={(x["variant"],x["seed"]):x for x in r["groups"]}; counts=Counter((x["variant"],x["seed"]) for x in r["rows"])
 assert all(counts[k]==6 for k in groups)
 for k,g in groups.items(): assert all(x["prefix_sha256"]==g["prefix_sha256"] for x in r["rows"] if (x["variant"],x["seed"])==k)
 hit=[x for x in r["rows"] if x["ko_by_240"]]; assert len(hit)==1 and hit[0]["arm"]=="shine" and hit[0]["damage_dealt_240"]>0
 a1=json.loads((a.root/"arena_high.json").read_text()); a2=json.loads((a.root/"macro_arena_high.json").read_text())
 assert a1["summary"]["attempted_games"]==a2["summary"]["attempted_games"]==6
 assert a1["summary"]["roots_found"]==a2["summary"]["roots_found"]==0
 assert len(a1["arms"])==len(a2["arms"])==9 and a1["equal_arm_coverage_required"] and a2["equal_arm_coverage_required"]
 forbidden={"opponent_action","faynt_action","opponent_buttons","target_action"}
 def walk(x):
  if isinstance(x,dict):
   assert not(set(x)&forbidden)
   for v in x.values(): walk(v)
  elif isinstance(x,list):
   for v in x: walk(v)
 walk(r)
 out={"schema":"fox_contact_ko_support_verify.v1","status":"PASS","result_sha256":sha(a.root/"result.json"),
      "extension_sha256":{"arena_high.json":sha(a.root/"arena_high.json"),"macro_arena_high.json":sha(a.root/"macro_arena_high.json")},
      "code_sha256":{n:sha(a.root/n) for n in ("run.py","arena_high.py","macro_arena_high.py","analyze.py")}}
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n"); print(json.dumps(out,sort_keys=True))
if __name__=="__main__": main()
