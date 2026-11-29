#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import numpy as np
FIELDS=("max_close_percent","max_edge30_percent","max_edge40_percent","max_edge_x_at_close","damage_dealt","damage_taken")
def stats(x):
 a=np.asarray(x,float);return {"mean":float(a.mean()),"median":float(np.median(a)),"p25":float(np.quantile(a,.25)),"p75":float(np.quantile(a,.75)),"max":float(a.max())}
def main():
 p=argparse.ArgumentParser();p.add_argument("--result",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();r=json.loads(a.result.read_text())
 out={"schema":"fox_contact_frontier_curriculum_report.v1","levels":r["levels"],"holdout":{}}
 for i,name in enumerate(("prior","champion")):
  games=[x for x in r["holdout"]["games"] if x["candidate"]==i];s=r["holdout"]["summary"][i]
  out["holdout"][name]={"games":len(games),"coverage":s["coverage"],"stocks_taken":s["stocks_taken"],"raw_stock_games":s["raw_stock_games"],"damage_dealt":s["damage_dealt"],
   "damage_taken":s["damage_taken"],"distributions":{f:stats([x[f] for x in games]) for f in FIELDS}}
 out["progression"]=[{"generation":x["generation"],"target":x["target_name"],"accepted":x["accepted"],
  "best_target_coverage":x["keys"][x["best"]][0]} for x in r["trace"]]
 out["verdict"]="Frontier signal transfers sparsely: champion reaches edge40/high-percent and one raw stock on holdout, but loses close/damage coverage; continue as frontier curriculum, not Arena promotion."
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n");print(json.dumps(out["holdout"],sort_keys=True))
if __name__=="__main__":main()
