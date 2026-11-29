#!/usr/bin/env python3
import argparse,hashlib,json
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 r=json.loads((a.root/"result.json").read_text());q=json.loads((a.root/"report.json").read_text());m=json.loads((a.root/"policy.json").read_text())
 assert r["schema"]=="fox_contact_frontier_curriculum.v1" and r["config"]["opponent_actions_as_labels"] is False
 assert r["config"]["holdout_seeds"]==[93269100+i for i in range(8)]
 assert [x["target_name"] for x in r["trace"]]==["close_20pct","edge30_25pct","edge40_45pct"]
 assert all(x["accepted"] for x in r["trace"])
 prior,champ=r["holdout"]["summary"]
 assert prior["coverage"]["close_20pct"]==2 and champ["coverage"]["close_20pct"]==4
 assert prior["coverage"]["edge30_25pct"]==champ["coverage"]["edge30_25pct"]==1
 assert prior["coverage"]["edge40_45pct"]==champ["coverage"]["edge40_45pct"]==0
 assert prior["stocks_taken"]==0 and champ["stocks_taken"]==1 and champ["coverage"]["stock"]==0
 assert champ["damage_taken"]>prior["damage_taken"] and champ["damage_dealt"]>prior["damage_dealt"]
 assert m["training_result_sha256"]==sha(a.root/"result.json") and len(m["weights"])==8
 forbidden={"opponent_action","faynt_action","opponent_buttons","target_action"}
 def walk(x):
  if isinstance(x,dict):
   assert not(set(x)&forbidden)
   for v in x.values():walk(v)
  elif isinstance(x,list):
   for v in x:walk(v)
 walk(r)
 out={"schema":"fox_contact_frontier_curriculum_verify.v1","status":"PASS","artifact_sha256":{n:sha(a.root/n) for n in ("result.json","report.json","policy.json")},
  "code_sha256":{n:sha(a.root/n) for n in ("train.py","analyze.py","export.py")}}
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n");print(json.dumps(out,sort_keys=True))
if __name__=="__main__":main()
