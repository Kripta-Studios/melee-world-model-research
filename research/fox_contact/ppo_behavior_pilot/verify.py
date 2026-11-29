#!/usr/bin/env python3
import argparse,hashlib,json
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--selector",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 r=json.loads((a.root/"result.json").read_text());m=json.loads((a.root/"policy.json").read_text());b=r["final_behavior"]
 assert r["schema"]=="fox_contact_ppo_behavior_pilot.v1" and r["prior_scale"]==.05 and r["initial_argmax_preserved_by_positive_scaling"]
 assert r["delay"]==0 and r["no_opponent_actions_as_labels"] and len(r["trace"])==15
 assert .01<=b["kl_mean"]<=.03 and b["coupled_sample_changed_fraction"]>=.05 and b["argmax_changed"]==0
 for opponent in ("own_parent","10M-Base","10M-Arena"):
  for mode in ("argmax","sampled"):
   e=r["evaluation"][opponent][mode];assert e["max_frame"]==3600 and e["delay"]==0 and e["control"]["games"]==e["ppo"]["games"]==4
 assert r["evaluation"]["10M-Arena"]["sampled"]["ppo"]["stocks_taken"]==0
 assert r["evaluation"]["10M-Base"]["argmax"]["ppo"]["stocks_taken"]==1
 assert r["evaluation"]["10M-Base"]["sampled"]["ppo"]["stocks_lost"]<r["evaluation"]["10M-Base"]["sampled"]["control"]["stocks_lost"]
 assert m["training_result_sha256"]==sha(a.root/"result.json") and m["parent_selector_sha256"]==sha(a.selector)
 forbidden={"opponent_action","faynt_action","opponent_buttons","target_action"}
 def walk(x):
  if isinstance(x,dict):
   assert not(set(x)&forbidden)
   for v in x.values():walk(v)
  elif isinstance(x,list):
   for v in x:walk(v)
 walk(r)
 out={"schema":"fox_contact_ppo_behavior_verify.v1","status":"PASS","decision":"NO-PROMOTION_MIXED",
  "artifact_sha256":{n:sha(a.root/n) for n in ("result.json","policy.json")},"code_sha256":{n:sha(a.root/n) for n in ("train.py","export.py")}}
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n");print(json.dumps(out,sort_keys=True))
if __name__=="__main__":main()
