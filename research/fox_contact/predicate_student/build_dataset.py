#!/usr/bin/env python3
"""Reuse v5/v4-DAGGER tables and add disjoint threshold challenges."""
from __future__ import annotations
import argparse,copy,hashlib,json
from pathlib import Path
from types import SimpleNamespace as S
import melee,numpy as np
from research.fox_contact.duelist.policy_v4 import ContactDuelistPolicy
from research.fox_contact.student.winner import BASE_FEATURES,KEYS,vec
from research.fox_contact.predicate_student.predicates import transform

TEACHER_SHA="79909b26d6f69f695a0f314b2a1648d5b92aafa4b49fc5aa54a12001dbf93155"
I={n:i for i,n in enumerate(BASE_FEATURES)}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def player(r,side):
 stem="me" if side=="me" else "opp";px="mx" if side=="me" else "ox";py="my" if side=="me" else "oy"
 def v(n):return float(r[I[f"{stem}_{n}"]])
 aid=int(round(v("action")*400))
 try:act=melee.Action(aid)
 except ValueError:act=melee.Action.STANDING
 x,y=float(r[I[px]]*80),float(r[I[py]]*50);ground=v("ground")>.5;vx=v("vx")*8
 return S(position=S(x=x,y=y),action=act,action_frame=v("frame")*60,on_ground=ground,facing=(v("facing_toward")>.5),
  off_stage=(v("off")>.5),percent=v("pct")*150,shield_strength=v("shield")*60,invulnerable=(v("invuln")>.5 if side=="opp" else False),
  speed_air_x_self=vx,speed_ground_x_self=vx,speed_x_attack=0.,speed_y_self=0.,speed_y_attack=0.,
  hitstun_frames_left=v("hitstun")*60,hitlag_left=0.,character=melee.Character.FOX,jumps_left=2)
def label(row):
 edge=float(row[I["edge"]]*90);stage=melee.Stage.FINAL_DESTINATION if edge>75 else melee.Stage.BATTLEFIELD
 me,op=player(row,"me"),player(row,"opp");dx=op.position.x-me.position.x
 # Stored facing predicates are perspective-dependent; reconstruct concrete facing.
 me.facing=(dx>=0) if row[I["me_facing_toward"]]>.5 else (dx<0)
 op.facing=(dx<0) if row[I["opp_facing_toward"]]>.5 else (dx>=0)
 d=ContactDuelistPolicy(1,2).decide(S(players={1:me,2:op},stage=stage))
 return KEYS.index(json.dumps(d,sort_keys=True))
def challenge(source,n,seed):
 rng=np.random.default_rng(seed);base=np.asarray(source);out=[];labels=[];kinds=[]
 gaps=np.array([7.49,7.51,11.99,12.01,12.99,13.01,13.99,14.01,16.99,17.01,17.99,18.01,24.99,25.01,28.99,29.01,41.99,42.01])
 dys=np.array([6.99,7.01,7.99,8.01,8.99,9.01,9.99,10.01,12.99,13.01]);margins=np.array([12.99,13.01,15.99,16.01])
 for k in range(n):
  r=base[int(rng.integers(len(base)))].copy();edge=float(r[I["edge"]]*90);mx=float(r[I["mx"]]*80);sgn=-1 if rng.random()<.5 else 1
  mode=k%3
  if mode==0:
   gap=float(rng.choice(gaps));ox=np.clip(mx+sgn*gap,-edge-8,edge+8);r[I["ox"]]=ox/80;r[I["dx"]]=(ox-mx)/80;r[I["gap"]]=abs(ox-mx)/100;kinds.append("gap")
  elif mode==1:
   dy=float(rng.choice(dys))*sgn;oy=float(r[I["my"]]*50)+dy;r[I["oy"]]=oy/50;r[I["dy"]]=dy/50;r[I["gap"]]=np.hypot(float(r[I["dx"]]*80),dy)/100;kinds.append("vertical")
  else:
   margin=float(rng.choice(margins));mx=sgn*(edge-margin);r[I["mx"]]=mx/80;r[I["me_edge_margin"]]=margin/40
   ox=float(r[I["ox"]]*80);r[I["dx"]]=(ox-mx)/80;r[I["gap"]]=abs(ox-mx)/100;kinds.append("edge")
  try:labels.append(label(r));out.append(r)
  except (ValueError,KeyError):pass
 return np.asarray(out,np.float32),np.asarray(labels,np.int64),np.asarray(kinds)

def canonical(n,seed):
 """Teacher-labelled causal boundary grid, independent of saved teacher decisions."""
 rng=np.random.default_rng(seed);out=[];labels=[];kinds=[]
 def actor(x,y=0.,action=melee.Action.STANDING,ground=True,facing=True,off=False,frame=8.,pct=0.):
  return S(position=S(x=float(x),y=float(y)),action=action,action_frame=float(frame),on_ground=ground,facing=facing,
   off_stage=off,percent=float(pct),shield_strength=60.,invulnerable=False,speed_air_x_self=0.,speed_ground_x_self=0.,
   speed_x_attack=0.,speed_y_self=0.,speed_y_attack=0.,hitstun_frames_left=0.,hitlag_left=0.,character=melee.Character.FOX,jumps_left=2)
 gaps=(4.99,5.,5.01,7.49,7.51,9.,11.99,12.,12.01,17.99,18.01,24.,29.,42.,50.)
 opp_actions=(melee.Action.STANDING,melee.Action.SHIELD,melee.Action.DAMAGE_HIGH_1,melee.Action.GRAB)
 for k in range(n):
  edge=85. if k%2 else 68.;kind=k%5;sgn=-1. if (k//5)%2 else 1.
  if kind==0: # exact neutral/contact thresholds, with modest nuisance variation
   gap=gaps[(k//10)%len(gaps)];mx=float(rng.choice((0.,sgn*(edge-14.),sgn*20.)));my=float(rng.choice((0.,1.,6.)))
   me=actor(mx,my,facing=sgn>0,pct=float(rng.choice((0.,60.,120.))));op=actor(mx+sgn*gap,my+float(rng.choice((0.,7.,9.))),action=opp_actions[(k//150)%len(opp_actions)],facing=sgn<0,frame=float(rng.choice((1.,5.,8.,14.))))
   tag="neutral_boundary"
  elif kind==1: # ledge guard must dominate ordinary neutral geometry
   me=actor(sgn*(edge+3.),0.,action=melee.Action.EDGE_HANGING,ground=False,facing=sgn<0);op=actor(float(rng.uniform(-20,20)),float(rng.choice((0.,8.))),facing=me.position.x>0)
   tag="ledge_guard"
  elif kind==2: # catching is a distinct adjacent ledge state
   me=actor(sgn*(edge+2.),0.,action=melee.Action.EDGE_CATCHING,ground=False,facing=sgn<0,frame=float(rng.choice((1.,4.,8.))));op=actor(float(rng.uniform(-15,15)),0.,facing=me.position.x>0)
   tag="ledge_guard"
  elif kind==3: # recovery guard, including just inside/outside the edge margin
   margin=float(rng.choice((12.99,13.01,15.99,16.01)));x=sgn*(edge-margin if k%10<5 else edge+float(rng.choice((1.,5.,10.))))
   me=actor(x,float(rng.choice((-18.,-5.,8.))),ground=False,facing=sgn<0,off=abs(x)>edge);op=actor(float(rng.uniform(-20,20)),0.,facing=x>0)
   tag="recovery_guard"
  else: # vertical bands used by uair/nair selection
   gap=float(rng.choice((8.,13.,17.,24.)));dy=float(rng.choice((6.99,7.01,9.99,10.01,12.99,13.01)));mx=float(rng.choice((0.,sgn*20.)))
   me=actor(mx,0.,facing=sgn>0);op=actor(mx+sgn*gap,dy,action=opp_actions[(k//25)%len(opp_actions)],facing=sgn<0,frame=float(rng.choice((2.,6.,12.))))
   tag="vertical_boundary"
  row=vec(me,op,edge);out.append(row);labels.append(label(row));kinds.append(tag)
 return np.asarray(out,np.float32),np.asarray(labels,np.int64),np.asarray(kinds)
def main():
 p=argparse.ArgumentParser();p.add_argument("--v5",type=Path,required=True);p.add_argument("--dagger",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 teacher=Path("research/fox_contact/duelist/policy_v4.py");assert sha(teacher)==TEACHER_SHA
 v5=dict(np.load(a.v5));dag=dict(np.load(a.dagger));dm=dag["train_source"]=="dagger_student_dolphin"
 cx,cy,ck=challenge(v5["train_x"],24000,73101);vx,vy,vk=challenge(v5["val_x"],9000,73102)
 gx,gy,gk=canonical(30000,73103);wx,wy,wk=canonical(10000,73104)
 train_raw=np.concatenate((v5["train_x"],dag["train_x"][dm],cx,gx));train_y=np.concatenate((v5["train_y"],dag["train_y"][dm],cy,gy));train_src=np.concatenate((v5["train_source"],dag["train_source"][dm],np.full(len(cx),"threshold_challenge"),np.full(len(gx),"canonical_boundary")))
 val_raw=np.concatenate((v5["val_x"],vx,wx));val_y=np.concatenate((v5["val_y"],vy,wy));val_src=np.concatenate((v5["val_source"],np.full(len(vx),"threshold_challenge"),np.full(len(wx),"canonical_boundary")))
 a.out.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.out/"predicate_samples.npz",train_x=transform(train_raw),train_y=train_y,train_source=train_src,val_x=transform(val_raw),val_y=val_y,val_source=val_src,feature_names=np.asarray(__import__('research.fox_contact.predicate_student.predicates',fromlist=['NAMES']).NAMES))
 man={"schema":"fox-contact-predicate-samples.v2","teacher_sha256":TEACHER_SHA,"contains_test":False,"sources":{"v5_sha256":sha(a.v5),"dagger_sha256":sha(a.dagger),"dagger_rows_reused":int(dm.sum())},"challenge":{"train_seed":73101,"validation_seed":73102,"train":len(cx),"validation":len(vx),"kinds_train":dict(zip(*np.unique(ck,return_counts=True))),"kinds_validation":dict(zip(*np.unique(vk,return_counts=True)))},"canonical":{"train_seed":73103,"validation_seed":73104,"train":len(gx),"validation":len(wx),"kinds_train":dict(zip(*np.unique(gk,return_counts=True))),"kinds_validation":dict(zip(*np.unique(wk,return_counts=True)))},"samples":{"train":len(train_y),"validation":len(val_y)},"features":len(__import__('research.fox_contact.predicate_student.predicates',fromlist=['NAMES']).NAMES)}
 (a.out/"dataset_manifest.json").write_text(json.dumps(man,indent=2,sort_keys=True,default=lambda x:int(x))+"\n");print(json.dumps(man,default=lambda x:int(x)))
if __name__=="__main__":main()
