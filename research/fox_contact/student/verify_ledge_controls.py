"""Target/control grid for the learned v4-teacher ledge intervention."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from types import SimpleNamespace as S
import melee
from research.fox_contact.duelist.test_policy import player
from research.fox_contact.student.winner_adapter import WinnerStudentPolicy
def main():
 p=argparse.ArgumentParser();p.add_argument("weights",type=Path);p.add_argument("out",type=Path);a=p.parse_args();policy=WinnerStudentPolicy(a.weights,1,2);rows=[]
 for side in (-1,1):
  for opp_x in (0,side*70):
   for action in (melee.Action.EDGE_CATCHING,melee.Action.EDGE_HANGING,melee.Action.FALLING,melee.Action.STANDING):
    me=player(side*73,-13 if action!=melee.Action.STANDING else 0,action=action,ground=action==melee.Action.STANDING,off=action!=melee.Action.STANDING,facing=side<0);op=player(opp_x,0,facing=opp_x<side*73);d=policy.decide(S(players={1:me,2:op},stage=melee.Stage.BATTLEFIELD));expected=action in (melee.Action.EDGE_CATCHING,melee.Action.EDGE_HANGING);rows.append({"side":side,"opp_x":opp_x,"state":action.name,"prediction":d,"expected_ledge":expected,"pass":(d["action"]=="ledge")==expected})
 out={"schema":"fox-contact-ledge-control-grid-v1","weights":a.weights.name,"cases":len(rows),"passed":sum(x["pass"] for x in rows),"false_positive_controls":sum((not x["expected_ledge"]) and x["prediction"]["action"]=="ledge" for x in rows),"rows":rows};a.out.write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out))
if __name__=="__main__":main()
