"""Offline DAgger-style queries to the frozen CPU9-winning Duelist teacher."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from types import SimpleNamespace as S
import melee, numpy as np
from melee_llm.state import edge_x
from research.fox_contact.duelist.policy_v4 import ContactDuelistPolicy
from research.fox_contact.student.winner import KEYS, vec

PLAYER=np.dtype([("pos","<f4",2),("vel","<f2",5),("percent","<f2"),("shield","<f2"),("state_age","<f2"),("hitstun","<f2"),("action","<u2"),("hitlag","u1"),("stocks","u1"),("jumps","u1"),("facing","i1"),("airborne","u1"),("invuln","u1")])
PAD=np.dtype([("stick","i1",2),("cstick","i1",2),("trigger","u1",2),("buttons","<u2")])
FRAME=np.dtype([("me",PLAYER),("opp",PLAYER),("me_pad",PAD),("opp_pad",PAD)])

TEACHER_SHA="79909b26d6f69f695a0f314b2a1648d5b92aafa4b49fc5aa54a12001dbf93155"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def player(a,edge=68):
 x,y=map(float,a["pos"]); v=a["vel"]
 try: action=melee.Action(int(a["action"]))
 except ValueError: action=melee.Action.STANDING
 return S(position=S(x=x,y=y),action=action,action_frame=float(a["state_age"]),on_ground=not bool(a["airborne"]),
  facing=bool(a["facing"]>0),off_stage=bool(abs(x)>edge+.5 or y< -1),percent=float(a["percent"]),
  shield_strength=float(a["shield"]),invulnerable=bool(a["invuln"]),speed_air_x_self=float(v[0]),
  speed_ground_x_self=float(v[1]),speed_y_self=float(v[2]),speed_x_attack=float(v[3]),speed_y_attack=float(v[4]),
  hitstun_frames_left=float(a["hitstun"]),hitlag_left=float(a["hitlag"]),character=melee.Character.FOX,jumps_left=int(a["jumps"]))
def label(me,op,stage):
 gs=S(players={1:me,2:op},stage=stage); d=ContactDuelistPolicy(1,2).decide(gs); return KEYS.index(json.dumps(d,sort_keys=True))
def replay(frames,games,val,n,stride,jitter,seed):
 names=sorted(np.unique(games["replay"][games["val"].astype(bool)==val].astype(str)))[:n]; chosen=set(names); rng=np.random.default_rng(seed); rows=[]
 for r,name in enumerate(games["replay"].astype(str)):
  if name not in chosen or bool(games["val"][r])!=val: continue
  off,L=int(games["offset"][r]),int(games["length"][r]); stage=melee.Stage.BATTLEFIELD if r%2 else melee.Stage.FINAL_DESTINATION
  for j in range(0,L,stride):
   me,op=player(frames[off+j]["me"]),player(frames[off+j]["opp"])
   variants=[(me,op,"replay")]
   if jitter and rng.random()<.3:
    import copy
    m,o=copy.deepcopy(me),copy.deepcopy(op); m.position.x+=rng.normal(0,5); o.position.x+=rng.normal(0,5); variants.append((m,o,"offpolicy_jitter"))
   for m,o,src in variants:
    try: rows.append((vec(m,o,float(edge_x(stage))),label(m,o,stage),src))
    except (ValueError,KeyError): pass
 return rows,names
def synthetic(n,seed):
 rng=np.random.default_rng(seed); actions=list(melee.Action); rows=[]
 for i in range(n):
  # Broad state grid, including shields, hitstun, aerials and offstage states.
  off=i%8==0; mx=float(rng.choice((-1,1))*rng.uniform(70,100) if off else rng.uniform(-60,60)); my=float(rng.uniform(-40,5) if off else rng.uniform(0,18)); gap=float(rng.uniform(.5,70)); ox=float(np.clip(mx+rng.choice((-1,1))*gap,-95,95))
  def p(x,y,ground,act): return S(position=S(x=x,y=y),action=act,action_frame=int(rng.integers(1,25)),on_ground=ground,facing=bool(rng.integers(2)),off_stage=bool(abs(x)>68 or y<0),percent=float(rng.uniform(0,140)),shield_strength=float(rng.uniform(10,60)),invulnerable=bool(rng.random()<.05),speed_air_x_self=float(rng.normal(0,2)),speed_ground_x_self=float(rng.normal(0,2)),speed_x_attack=0.,speed_y_self=0.,speed_y_attack=0.,hitstun_frames_left=float(rng.choice((0,0,0,6))),hitlag_left=0.,character=melee.Character.FOX,jumps_left=int(rng.integers(3)))
  ma=melee.Action.EDGE_HANGING if i%17==0 else (melee.Action.SHIELD if i%11==0 else (melee.Action.DAMAGE_HIGH_1 if i%13==0 else melee.Action.STANDING))
  oa=melee.Action.SHIELD if i%7==0 else (melee.Action.DAMAGE_HIGH_1 if i%5==0 else rng.choice(actions))
  me,op=p(mx,my,not off and rng.random()<.8,ma),p(ox,float(rng.uniform(0,25)),rng.random()<.8,oa)
  stage=melee.Stage.BATTLEFIELD if i%2 else melee.Stage.FINAL_DESTINATION
  try: rows.append((vec(me,op,float(edge_x(stage))),label(me,op,stage),"counterfactual_grid"))
  except (ValueError,KeyError): pass
 return rows
def pack(rows): return np.stack([r[0] for r in rows]),np.array([r[1] for r in rows]),np.array([r[2] for r in rows])
def main():
 p=argparse.ArgumentParser(); p.add_argument("dataset",type=Path); p.add_argument("out",type=Path); p.add_argument("--seed",type=int,default=20261129); a=p.parse_args()
 meta=json.loads((a.dataset/"meta.json").read_text()); assert meta["contains_test"] is False
 teacher=Path(__file__).parents[1]/"duelist"/"policy_v4.py"; assert sha(teacher).lower()==TEACHER_SHA.lower()
 games=dict(np.load(a.dataset/"games.npz")); frames=np.memmap(a.dataset/"frames.bin",FRAME,"r")
 tr,trn=replay(frames,games,False,96,24,True,a.seed); va,van=replay(frames,games,True,24,24,False,a.seed+1); tr+=synthetic(40000,a.seed+2); va+=synthetic(8000,a.seed+3)
 tx,ty,ts=pack(tr); vx,vy,vs=pack(va); a.out.mkdir(parents=True,exist_ok=True); np.savez_compressed(a.out/"winner_samples.npz",train_x=tx,train_y=ty,train_source=ts,val_x=vx,val_y=vy,val_source=vs)
 man={"schema":"fox-contact-winning-student-data-v2","contains_test":False,"teacher_sha256":TEACHER_SHA,"teacher_evidence":"Duelist v4 dev07 CPU9 Battlefield P1: win, 1 stock remaining","train_replays":len(trn),"validation_replays":len(van),"samples":{"train":len(tx),"validation":len(vx)},"class_counts":np.bincount(ty,minlength=len(KEYS)).tolist(),"validation_is_test":False}
 (a.out/"winner_manifest.json").write_text(json.dumps(man,indent=2)+"\n"); print(json.dumps(man))
if __name__=="__main__": main()
