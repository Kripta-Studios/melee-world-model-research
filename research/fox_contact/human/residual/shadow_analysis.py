"""Replay-aligned shadow analysis of conditional choices versus Duelist.

Outcomes are observational 60-frame proxies, not causal counterfactual returns.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
from types import SimpleNamespace as S
import melee, numpy as np
from research.own_fox.verify_replay_inputs import raw_frames
from research.fox_contact.duelist.policy import DuelistPolicy
from research.fox_contact.student.winner import DECISIONS
from .policy import ATTACK_ACTIONS, ATTACK_KEYS, ConditionalResidualDuelistPolicy, vec

def player(a,edge):
 x,y=map(float,a["pos"]);v=a["vel"]
 try: action=melee.Action(int(a["action"]))
 except ValueError: action=melee.Action.STANDING
 return S(position=S(x=x,y=y),action=action,action_frame=float(a["state_age"]),on_ground=not bool(a["airborne"]),facing=bool(a["facing"]>0),off_stage=bool(abs(x)>edge+.5 or y<0),percent=float(a["percent"]),shield_strength=float(a["shield"]),invulnerable=bool(a["invuln"]),speed_air_x_self=float(v[0]),speed_ground_x_self=float(v[1]),speed_y_self=float(v[2]),speed_x_attack=float(v[3]),speed_y_attack=float(v[4]),hitstun_frames_left=float(a["hitstun"]),hitlag_left=float(a["hitlag"]),character=melee.Character.FOX,jumps_left=int(a["jumps"]))
def positive_delta(values):return float(np.diff(values.astype(float),prepend=values[0]).clip(min=0).sum())
def analyze(path,weights,candidate_port,stage,arm):
 raw=raw_frames(path);ports=sorted({p for _,p in raw.players});port=candidate_port;opp=next(p for p in ports if p!=port);stage_enum=melee.Stage[stage];edge=68.4 if stage=="BATTLEFIELD" else 85.5657
 frames=[];f=0
 while True:
  q=raw.frame(f,port,opp)
  if q is None: break
  frames.append(q.copy());f+=1
 a=np.asarray(frames);teacher=DuelistPolicy(port,opp);res=ConditionalResidualDuelistPolicy(port,opp,weights);points=[]
 for i,q in enumerate(a):
  me,op=player(q["me"],edge),player(q["opp"],edge);gs=S(players={port:me,opp:op},stage=stage_enum);base=teacher.decide(gs)
  if base["action"] not in ATTACK_ACTIONS:continue
  lg=res._logits(vec(me,op));prob=np.exp(lg-lg.max());prob/=prob.sum();idx=int(prob.argmax());choice=dict(DECISIONS[ATTACK_KEYS[idx]])
  if choice==base:continue
  points.append((i,base,choice,float(prob[idx]),float(me.position.x),float(op.position.x),abs(float(op.position.x-me.position.x))))
 groups=[]
 for point in points:
  if groups and point[0]<=groups[-1][-1][0]+8 and point[1:3]==groups[-1][-1][1:3]:groups[-1].append(point)
  else:groups.append([point])
 rows=[]
 for g in groups:
  start,end=g[0][0],g[-1][0];hi=min(len(a),start+61);me_pct=a["me"][start:hi]["percent"];op_pct=a["opp"][start:hi]["percent"];me_st=a["me"][start:hi]["stocks"]
  dealt=positive_delta(op_pct);received=positive_delta(me_pct);death=bool(len(me_st)>1 and me_st.min()<me_st[0]);rows.append({"start":start,"end":end,"shadow_frames":len(g),"base":g[0][1],"residual":g[0][2],"confidence":g[0][3],"me_x":g[0][4],"opp_x":g[0][5],"gap":g[0][6],"damage_dealt_next60":dealt,"damage_received_next60":received,"death_next60":death,"hit_proxy":dealt>0,"value_proxy":dealt-received-100*death})
 return {"arm":arm,"stage":stage,"candidate_port":candidate_port,"replay_sha256":__import__("hashlib").sha256(path.read_bytes()).hexdigest(),"frames":len(a),"shadow_different_intervals":len(rows),"hit_intervals":sum(r["hit_proxy"] for r in rows),"positive_value_intervals":sum(r["value_proxy"]>0 for r in rows),"rows":rows}
def main():
 p=argparse.ArgumentParser();p.add_argument("weights",type=Path);p.add_argument("out",type=Path);p.add_argument("--cell",action="append",nargs=5,metavar=("REPLAY","PORT","STAGE","ARM","PAIR"),required=True);a=p.parse_args();games=[]
 for replay,port,stage,arm,pair in a.cell:
  z=analyze(Path(replay),a.weights,int(port),stage,arm);z["pair"]=pair;games.append(z)
 rows=[r for g in games for r in g["rows"]];out={"schema":"fox-contact-human-shadow-v1","outcome_window_frames":60,"causal":False,"games":games,"aggregate":{"intervals":len(rows),"hit_rate":sum(r["hit_proxy"] for r in rows)/max(1,len(rows)),"positive_value_rate":sum(r["value_proxy"]>0 for r in rows)/max(1,len(rows)),"death_rate":sum(r["death_next60"] for r in rows)/max(1,len(rows))}}
 a.out.write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out["aggregate"]))
if __name__=="__main__":main()
