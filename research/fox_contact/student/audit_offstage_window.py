"""Compare learned and teacher decisions over a selected replay window."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace as S
import melee,numpy as np
from melee_llm.state import edge_x
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/"pilot"/"e0"))
from parse_a6 import parse_game
from research.fox_contact.duelist.policy import DuelistPolicy
from research.fox_contact.duelist.policy_v4 import ContactDuelistPolicy
from research.fox_contact.student.append_dagger import player
from research.fox_contact.student.winner import DECISIONS,tree_predict,vec
def main():
 p=argparse.ArgumentParser();p.add_argument("replay",type=Path);p.add_argument("v5",type=Path);p.add_argument("v6",type=Path);p.add_argument("--port",type=int,required=True);p.add_argument("--stage",choices=("BATTLEFIELD","FINAL_DESTINATION"),required=True);p.add_argument("--start",type=int,required=True);p.add_argument("--end",type=int,required=True);p.add_argument("--stride",type=int,default=8);p.add_argument("--out",type=Path);a=p.parse_args();d,m=parse_game(str(a.replay));own=list(m["ports"]).index(a.port-1);opp=1-own;stage=melee.Stage[a.stage];edge=float(edge_x(stage));w5,w6=dict(np.load(a.v5)),dict(np.load(a.v6));t1,t4=DuelistPolicy(1,2),ContactDuelistPolicy(1,2);ix=np.flatnonzero((d["frame_id"]>=a.start)&(d["frame_id"]<=a.end));rows=[]
 for i in ix[::a.stride]:
  me,op=player(d,i,own,edge),player(d,i,opp,edge);x=vec(me,op,edge);gs=S(players={1:me,2:op},stage=stage);rows.append({"frame":int(d["frame_id"][i]),"own":{"xy":[float(me.position.x),float(me.position.y)],"percent":float(me.percent),"action":me.action.name,"action_frame":float(me.action_frame),"jumps":int(me.jumps_left),"off_stage":bool(me.off_stage)},"opp":{"xy":[float(op.position.x),float(op.position.y)],"percent":float(op.percent),"action":op.action.name},"control":{"joy":[float(d["joy_x"][i,own]),float(d["joy_y"][i,own])],"buttons":int(d["buttons_phys"][i,own])},"v5":dict(DECISIONS[tree_predict(w5,x)]),"v6":dict(DECISIONS[tree_predict(w6,x)]),"teacher_v1":t1.decide(gs),"teacher_v4":t4.decide(gs)})
 out={"schema":"fox-contact-offstage-window-audit-v1","range":[a.start,a.end],"stride":a.stride,"rows":rows};text=json.dumps(out,indent=2)+"\n";print(text);a.out and a.out.write_text(text)
if __name__=="__main__":main()
