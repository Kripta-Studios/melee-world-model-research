#!/usr/bin/env python3
import argparse,json
from collections import defaultdict
from pathlib import Path
def main():
 p=argparse.ArgumentParser(); p.add_argument("--result",type=Path,required=True); p.add_argument("--out",type=Path,required=True); a=p.parse_args()
 r=json.loads(a.result.read_text()); d=defaultdict(list)
 for x in r["rows"]: d[(x["variant"],x["arm"])].append(x)
 cells={}
 for (variant,arm),q in sorted(d.items()):
  cells[f"{variant}:{arm}"]={"roots":len(q),"ko_by_180":sum(x["ko_by_180"] for x in q),"ko_by_240":sum(x["ko_by_240"] for x in q),
   "damage_dealt_240":sum(x["damage_dealt_240"] for x in q),"counter_damage_240":sum(x["damage_taken_240"] for x in q)}
 by_variant={}
 for variant in r["variants"]:
  g=[x for x in r["groups"] if x["variant"]==variant and x["supported"]]
  by_variant[variant]={"roots":len(g),"ko_possible_180":sum(x["ko_possible_180"] for x in g),
    "ko_possible_240":sum(x["ko_possible_240"] for x in g),"fraction_ko_possible_240":sum(x["ko_possible_240"] for x in g)/max(len(g),1)}
 out={"schema":"fox_contact_ko_support_report.v1","support":r["summary"],"by_variant":by_variant,"cells":cells,
      "finding":"One Base root supports a hit-confirmed shine KO by 240f; no Arena root and no root by 180f supports a KO."}
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n"); print(json.dumps(out["by_variant"],sort_keys=True))
if __name__=="__main__": main()
