"""Append teacher labels from prior student Dolphin trajectories (not evaluation)."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace as S
import melee,numpy as np
from melee_llm.state import edge_x
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/"pilot"/"e0"))
from parse_a6 import parse_game
from research.fox_contact.duelist.policy import DuelistPolicy
from research.fox_contact.student.winner import KEYS,tree_predict,vec
def player(d,i,k,edge):
 x,y=float(d["pos_x"][i,k]),float(d["pos_y"][i,k]); act=melee.Action(int(d["action"][i,k])); air=bool(d["airborne"][i,k])
 return S(position=S(x=x,y=y),action=act,action_frame=float(d["action_frame"][i,k]),on_ground=not air,facing=bool(d["facing"][i,k]>0),off_stage=bool(abs(x)>edge+.5 or y< -1),percent=float(d["percent"][i,k]),shield_strength=float(d["shield"][i,k]),invulnerable=bool(d["hurtbox"][i,k]),speed_air_x_self=float(d["vel_air_x_self"][i,k]),speed_ground_x_self=float(d["vel_ground_x_self"][i,k]),speed_x_attack=float(d["vel_x_attack"][i,k]),speed_y_self=float(d["vel_y_self"][i,k]),speed_y_attack=float(d["vel_y_attack"][i,k]),hitstun_frames_left=float(d["hitstun_left"][i,k]),hitlag_left=float(d["hitlag_left"][i,k]),character=melee.Character.FOX,jumps_left=int(d["jumps_left"][i,k]))
def main():
 p=argparse.ArgumentParser();p.add_argument("base",type=Path);p.add_argument("tree",type=Path);p.add_argument("out",type=Path);p.add_argument("--game",action="append",required=True,help="STAGE,PORT,PATH");p.add_argument("--stride",type=int,default=2);a=p.parse_args();base=dict(np.load(a.base));w=dict(np.load(a.tree));xs=[];ys=[];summ=[]
 for spec in a.game:
  st,port,path=spec.split(",",2);stage=melee.Stage[st];edge=float(edge_x(stage));d,m=parse_game(path);own=list(m["ports"]).index(int(port)-1);opp=1-own;policy=DuelistPolicy(1,2);n=agree=0;counts={}
  for i in range(0,len(d["frame_id"]),a.stride):
   try:
    me,op=player(d,i,own,edge),player(d,i,opp,edge);x=vec(me,op,edge);gs=S(players={1:me,2:op},stage=stage);key=json.dumps(policy.decide(gs),sort_keys=True);y=KEYS.index(key);pred=tree_predict(w,x);xs.append(x);ys.append(y);n+=1;agree+=pred==y;counts[f"{KEYS[pred]} -> {key}"]=counts.get(f"{KEYS[pred]} -> {key}",0)+int(pred!=y)
   except (ValueError,KeyError): pass
  summ.append({"path":Path(path).name,"stage":st,"port":int(port),"samples":n,"shadow_accuracy":agree/n,"top_disagreements":sorted(((v,k) for k,v in counts.items() if v),reverse=True)[:8]})
 x=np.concatenate([base["train_x"],np.stack(xs)]);y=np.concatenate([base["train_y"],np.asarray(ys)]);src=np.concatenate([base["train_source"],np.full(len(xs),"dagger_student_dolphin")]);a.out.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.out/"winner_samples.npz",train_x=x,train_y=y,train_source=src,val_x=base["val_x"],val_y=base["val_y"],val_source=base["val_source"]);(a.out/"dagger_manifest.json").write_text(json.dumps({"schema":"fox-contact-student-dagger-v1","contains_test":False,"prior_games_reclassified_as_training":summ,"samples_added":len(xs)},indent=2)+"\n");print(json.dumps(summ,indent=2))
if __name__=="__main__":main()
