#!/usr/bin/env python3
import argparse,hashlib,json
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--result",type=Path,required=True);p.add_argument("--selector",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();r=json.loads(a.result.read_text())
 out={"schema":"fox_contact_ppo_behavior_policy.v1","delay":r["delay"],"prior_scale":r["prior_scale"],"training_temperature":r["training_temperature"],
  "actor_weights":r["weights"]["actor"],"critic":r["weights"]["critic"],"training_result_sha256":sha(a.result),"parent_selector_sha256":sha(a.selector),
  "promotion":False,"reason":"measured behavior changed, but held-out Arena evidence is mixed and takes zero stocks"}
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
