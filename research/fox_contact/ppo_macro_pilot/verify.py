#!/usr/bin/env python3
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--selector",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 r=json.loads((a.root/"result.json").read_text());s=json.loads(a.selector.read_text());m=json.loads((a.root/"policy.json").read_text())
 assert r["schema"]=="fox_contact_ppo_macro_pilot.v1" and r["pool"]["base_fraction"]==2/6 and not r["pool"]["arena_in_pool"]
 assert r["delay"]==0 and r["no_opponent_actions_as_labels"] is True and len(r["trace"])==6
 delta=float(np.max(np.abs(np.asarray(r["weights"]["actor"])-np.asarray(s["weights"]))));assert delta>0
 for variant in ("10M-Base","10M-Arena"):
  e=r["evaluation"][variant];assert e["control"]==e["ppo"] and len(e["control_games"])==len(e["ppo_games"])==8
 assert r["evaluation"]["10M-Base"]["ppo"]["stocks_taken"]==4
 assert r["evaluation"]["10M-Arena"]["ppo"]["stocks_taken"]==0
 assert m["training_result_sha256"]==sha(a.root/"result.json") and m["initial_selector_sha256"]==sha(a.selector)
 forbidden={"opponent_action","faynt_action","opponent_buttons","target_action"}
 def walk(x):
  if isinstance(x,dict):
   assert not(set(x)&forbidden)
   for v in x.values():walk(v)
  elif isinstance(x,list):
   for v in x:walk(v)
 walk(r)
 out={"schema":"fox_contact_ppo_macro_verify.v1","status":"PASS","decision":"NO-GO","actor_max_abs_delta":delta,
  "artifact_sha256":{n:sha(a.root/n) for n in ("result.json","policy.json")},"code_sha256":{n:sha(a.root/n) for n in ("train.py","export.py")}}
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n");print(json.dumps(out,sort_keys=True))
if __name__=="__main__":main()
