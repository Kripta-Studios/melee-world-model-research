#!/usr/bin/env python3
import argparse,hashlib,json
from pathlib import Path
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(); p.add_argument("--root",type=Path,required=True); p.add_argument("--out",type=Path,required=True); a=p.parse_args()
 r=json.loads((a.root/"result.json").read_text()); e=json.loads((a.root/"evaluation.json").read_text()); m=json.loads((a.root/"policy.json").read_text())
 assert r["schema"]=="fox_contact_conversion_q_train.v1" and len(r["rows"])==36
 assert e["fresh_natural_seeds"]==[81265100,81265101,81265102,81265103]
 assert e["conversion_q"]["games_covered"]==8 and e["conversion_q"]["triggers"]==58
 assert e["conversion_q"]["stocks_taken"]==e["backbone"]["stocks_taken"]==0
 assert m["training_result_sha256"]==sha(a.root/"result.json")
 forbidden={"opponent_action","faynt_action","opponent_buttons","target_action"}
 def walk(x):
  if isinstance(x,dict):
   assert not(set(x)&forbidden)
   for v in x.values(): walk(v)
  elif isinstance(x,list):
   for v in x: walk(v)
 walk(r); walk(e)
 out={"schema":"fox_contact_conversion_q_verify.v1","status":"PASS","decision":"NO-GO",
      "artifact_sha256":{n:sha(a.root/n) for n in ("result.json","evaluation.json","policy.json")},
      "code_sha256":{n:sha(a.root/n) for n in ("train.py","evaluate.py","adapter.py")}}
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n"); print(json.dumps(out,sort_keys=True))
if __name__=="__main__": main()
