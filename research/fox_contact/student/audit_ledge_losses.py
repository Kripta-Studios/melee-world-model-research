"""Audit ledge episodes preceding every stock loss in a student replay."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace as S
import melee,numpy as np
from melee_llm.state import LEDGE,edge_x
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/"pilot"/"e0"))
from parse_a6 import parse_game
from research.fox_contact.duelist.policy_v4 import ContactDuelistPolicy
from research.fox_contact.student.append_dagger import player
from research.fox_contact.student.winner import DECISIONS,tree_predict,vec
def runs(ix):
 if not len(ix): return []
 cuts=np.flatnonzero(np.diff(ix)>1)+1;return [(int(x[0]),int(x[-1])) for x in np.split(ix,cuts)]
def main():
 p=argparse.ArgumentParser();p.add_argument("replay",type=Path);p.add_argument("tree",type=Path);p.add_argument("--port",type=int,required=True);p.add_argument("--stage",choices=("BATTLEFIELD","FINAL_DESTINATION"),required=True);p.add_argument("--out",type=Path);a=p.parse_args();d,m=parse_game(str(a.replay));own=list(m["ports"]).index(a.port-1);opp=1-own;stage=melee.Stage[a.stage];edge=float(edge_x(stage));w=dict(np.load(a.tree));ledges={x.value for x in LEDGE};loss=np.flatnonzero((d["stocks"][:-1,own]>d["stocks"][1:,own]))+1;episodes=[];stock_start=0
 for loss_i in loss:
  eps=runs(np.flatnonzero(np.isin(d["action"][stock_start:loss_i,own],list(ledges)))+stock_start)
  rows=[]
  for begin,end in eps:
   me,op=player(d,begin,own,edge),player(d,begin,opp,edge);x=vec(me,op,edge);pred=dict(DECISIONS[tree_predict(w,x)]);teacher=ContactDuelistPolicy(1,2).decide(S(players={1:me,2:op},stage=stage));after=min(end+1,loss_i)
   rows.append({"start_frame":int(d["frame_id"][begin]),"end_frame":int(d["frame_id"][end]),"duration":end-begin+1,"action_start":me.action.name,"student_shadow":pred,"teacher_v4":teacher,"own_percent":float(d["percent"][begin,own]),"own_xy":[float(d["pos_x"][begin,own]),float(d["pos_y"][begin,own])],"opp_action":op.action.name,"opp_percent":float(op.percent),"opp_xy":[float(op.position.x),float(op.position.y)],"gap":abs(float(op.position.x-me.position.x)),"control_start":{"joy":[float(d["joy_x"][begin,own]),float(d["joy_y"][begin,own])],"buttons":int(d["buttons_phys"][begin,own])},"first_after":{"frame":int(d["frame_id"][after]),"action":melee.Action(int(d["action"][after,own])).name,"xy":[float(d["pos_x"][after,own]),float(d["pos_y"][after,own])],"joy":[float(d["joy_x"][after,own]),float(d["joy_y"][after,own])]}})
  episodes.append({"stock_lost_at":int(d["frame_id"][loss_i]),"percent_at_loss":float(d["percent"][loss_i,own]),"ledge_episodes":rows,"last_ledge_to_loss":None if not eps else int(loss_i-eps[-1][1])});stock_start=int(loss_i)
 out={"schema":"fox-contact-student-base-ledge-audit-v1","candidate_port":a.port,"stage":a.stage,"losses":episodes};text=json.dumps(out,indent=2)+"\n";print(text);a.out and a.out.write_text(text)
if __name__=="__main__":main()
