"""Shadow-evaluate old/new students against v4 on a completed replay."""
from __future__ import annotations
import argparse,json,sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as S
import melee,numpy as np
from melee_llm.state import LEDGE,edge_x
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/"pilot"/"e0"))
from parse_a6 import parse_game
from research.fox_contact.duelist.policy_v4 import ContactDuelistPolicy
from research.fox_contact.student.append_dagger import player
from research.fox_contact.student.winner import DECISIONS,KEYS,tree_predict,vec
def main():
 p=argparse.ArgumentParser();p.add_argument("replay",type=Path);p.add_argument("old",type=Path);p.add_argument("new",type=Path);p.add_argument("--port",type=int,required=True);p.add_argument("--stage",choices=("BATTLEFIELD","FINAL_DESTINATION"),required=True);p.add_argument("--out",type=Path);a=p.parse_args();d,m=parse_game(str(a.replay));own=list(m["ports"]).index(a.port-1);opp=1-own;stage=melee.Stage[a.stage];edge=float(edge_x(stage));old,new=dict(np.load(a.old)),dict(np.load(a.new));teacher=ContactDuelistPolicy(1,2);n=ledge=outside=agree_old=agree_new=ledge_ok=outside_ok=changed=changed_ledge=false_ledge=0;conf=Counter()
 for i in range(len(d["frame_id"])):
  try:
   me,op=player(d,i,own,edge),player(d,i,opp,edge);x=vec(me,op,edge);gs=S(players={1:me,2:op},stage=stage);truth=KEYS.index(json.dumps(teacher.decide(gs),sort_keys=True));po=tree_predict(old,x);pn=tree_predict(new,x);on=me.action in LEDGE;n+=1;ledge+=on;outside+=not on;agree_old+=po==truth;agree_new+=pn==truth;ledge_ok+=on and pn==truth;outside_ok+=(not on) and pn==truth;changed+=po!=pn;changed_ledge+=on and po!=pn;false_ledge+=(not on) and DECISIONS[pn]["action"]=="ledge";conf[(DECISIONS[pn]["action"],DECISIONS[truth]["action"])]+=1
  except (ValueError,KeyError): pass
 out={"schema":"fox-contact-ledge-selector-shadow-v1","frames":n,"ledge_frames":ledge,"outside_frames":outside,"old_teacher_accuracy":agree_old/n,"new_teacher_accuracy":agree_new/n,"new_ledge_accuracy":ledge_ok/ledge,"new_outside_accuracy":outside_ok/outside,"changed_frames":changed,"changed_ledge_frames":changed_ledge,"false_ledge_outside":false_ledge,"top_new_confusions":[{"predicted":x[0][0],"teacher":x[0][1],"n":x[1]} for x in conf.most_common(12)]};text=json.dumps(out,indent=2)+"\n";print(text);a.out and a.out.write_text(text)
if __name__=="__main__":main()
