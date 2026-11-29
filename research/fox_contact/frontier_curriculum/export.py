#!/usr/bin/env python3
import argparse,hashlib,json
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--result",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();r=json.loads(a.result.read_text())
 out={"schema":"fox_contact_frontier_curriculum_policy.v1","tactics":["duelist","approach","nair","usmash","grab","laser","shield","dash_dance"],
  "n_features":10,"weights":r["champion_weights"],"training_result_sha256":sha(a.result),"opponent":"frozen Faynt-10M-Arena",
  "selection":r["config"]["selection"]}
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
