#!/usr/bin/env python3
import argparse,hashlib,json
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--result",type=Path,required=True);p.add_argument("--selector",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();r=json.loads(a.result.read_text())
 out={"schema":"fox_contact_ppo_macro_policy.v1","delay":r["delay"],"tactics":["duelist","approach","nair","usmash","grab","laser","shield","dash_dance"],
  "actor_weights":r["weights"]["actor"],"critic":r["weights"]["critic"],"training_result_sha256":sha(a.result),"initial_selector_sha256":sha(a.selector),
  "promotion":False,"reason":"PPO changed weights but deterministic full-game evaluation was identical to frozen control"}
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
