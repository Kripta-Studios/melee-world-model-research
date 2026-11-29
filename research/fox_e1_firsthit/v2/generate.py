#!/usr/bin/env python3
"""Natural-history exact-branch dataset for the real W1-L bridge."""
from __future__ import annotations
import argparse, hashlib, json, platform, subprocess, sys, time
from collections import Counter, deque
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent; SEARCH=HERE.parents[1]/"own_fox"/"search"
sys.path.insert(0,str(SEARCH)); from planner import joint_topk
A_BUTTON=0x0100
X_BUTTON=0x0400
R_BUTTON=0x0020

def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def digest(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
def decode_pair(to_inputs,centers,dtype,own,opp):
 out=np.zeros((1,2),dtype=dtype); q={h:np.asarray([[own[h],opp[h]]],dtype=np.int64) for h in own};to_inputs(q,centers,out);return out
def reactive(me,opp,dtype):
 out=np.zeros((),dtype=dtype);dx=float(opp["pos_x"]-me["pos_x"])
 if abs(dx)>5:out["main_x"]=80 if dx>0 else -80
 else:out["buttons"]=A_BUTTON
 return out
def exploratory_approach(me,opp,dtype,rng,frame,side):
 out=reactive(me,opp,dtype);dx=float(opp["pos_x"]-me["pos_x"])
 if abs(dx)>5:
  out["main_y"]=int(rng.choice((-40,0,0,0,40)))
  if (frame+side*7)%int(rng.integers(23,38))==0:out["buttons"]=X_BUTTON
 else:
  q=int(rng.integers(0,6))
  if q==0:out["buttons"]=R_BUTTON;out["r"]=180
  elif q==1:out["main_x"]=-45 if dx>0 else 45;out["buttons"]=0
 return out
def classify(root,seq):
 oe=pe=None
 for i,s in enumerate(seq,1):
  if oe is None and (float(s[0]["percent"])>float(root[0]["percent"])+1e-4 or int(s[0]["stocks"])<int(root[0]["stocks"])):oe=i
  if pe is None and (float(s[1]["percent"])>float(root[1]["percent"])+1e-4 or int(s[1]["stocks"])<int(root[1]["stocks"])):pe=i
  if oe is not None and pe is not None:break
 if oe is None and pe is None:return "no_event",oe,pe
 if oe==pe:return "tie",oe,pe
 return ("own_first" if pe is not None and (oe is None or pe<oe) else "received_first"),oe,pe
def git_info(path):
 def q(*args):
  try:return subprocess.check_output(["git","-C",str(path),*args],text=True).strip()
  except Exception:return None
 return {"head":q("rev-parse","HEAD"),"status_porcelain":q("status","--porcelain")}

def collect(model,ck,source,seed,stage,cfg):
 from meleebot.rl.env import SelfPlay,to_inputs
 from meleebot.rl.policy import Actor
 from meleebot.schema import CHARACTERS
 fox=CHARACTERS.index("FOX"); max_frame=7200
 env=SelfPlay(1,lambda rng,i:(stage,fox,fox),seed=seed,max_frame=max_frame,ring=256)
 actors=[Actor(model,ck,[0],s,delay=0,rank="UNKNOWN",win=None,temperature=1.,device="cpu",graphs=False) for s in (0,1)]
 native=env.env;dtype=native.raw_action_view.dtype["players"].base; workspace=native.checkpoint(0)
 frames,fid=env.frames.copy(),env.frame_id.copy(); hs=deque(maxlen=16);ha=deque(maxlen=16); roots=[];rows=[];fails=0;last_root=-10**9
 rng=np.random.default_rng(seed)
 def restore():
  native.rollback(0,workspace)
  if native.t>=native.length:native.reset_cursor()
  native.observe()
 try:
  for _ in range(max_frame+900):
   start,active=fid==0,fid>=0; hidden=[]
   for side in (0,1):
    chars=env.chars if side==0 else env.chars[:,::-1];tok=actors[side].tokens(frames[:,side],start,chars,env.stage);hidden.append(actors[side].hidden(tok,start,active)[0])
   own=joint_topk(model,hidden[0],4);opp=joint_topk(model,hidden[1],1)[0];top=decode_pair(to_inputs,actors[0].centers,dtype,own[0].choice,opp.choice)
   frame=int(max(fid[0],-1));slots=native.current_frame[0]["slots"][:2]
   distance=float(np.hypot(float(slots[1]["pos_x"]-slots[0]["pos_x"]),float(slots[1]["pos_y"]-slots[0]["pos_y"])))
   eligible=(bool(active[0]) and frame>=120 and len(hs)==16 and hs[-1].tobytes()==slots.tobytes() and 2<=distance<=30 and
     all(int(p["stocks"])>0 and int(p["hitlag"])==0 and int(p["hitstun"])==0 for p in slots) and frame-last_root>=12)
   if eligible and len(roots)<cfg["roots_per_seed"]:
    native.checkpoint(0,out=workspace);root=slots.copy();root_bytes=root.tobytes();root_hash=digest(workspace);ri=len(roots);plans=[]
    rid=f"{seed}:{stage}:{frame}"
    for ci,c in enumerate(own):
     restore(); seq=[]; plan=np.zeros((4,2),dtype=dtype); first=decode_pair(to_inputs,actors[0].centers,dtype,c.choice,opp.choice)[0,0]
     t0=time.perf_counter_ns()
     for j in range(90):
      if native.t>=native.length:native.reset_cursor()
      cur=native.current_frame[0]["slots"][:2]; pair=np.zeros(2,dtype=dtype)
      pair[0]=first if j<4 else reactive(cur[0],cur[1],dtype);pair[1]=reactive(cur[1],cur[0],dtype)
      if j<4:plan[j]=pair
      native.raw_action_view[native.t]["players"][0,:2]=pair;native.step();seq.append(native.current_frame[0]["slots"][:2].copy())
     out,oe,pe=classify(root,seq);plans.append(plan)
     rows.append({"root_id":rid,"root_index":ri,"candidate_id":ci,"split":cfg["split"],"seed":seed,"stage":stage,"frame":frame,
       "root_digest":root_hash,"distance":distance,"outcome":out,"own_event_frame":oe,"opp_event_frame":pe,"horizon":90,
       "bc_logp":float(c.logp),"heads":{k:int(v) for k,v in c.choice.items()},"branch_latency_ns":time.perf_counter_ns()-t0})
    restore();restored=native.current_frame[0]["slots"][:2].tobytes()==root_bytes and digest(workspace)==root_hash;fails+=int(not restored)
    roots.append({"history_slots":np.stack(hs),"history_actions":np.stack(ha),"candidate_plans":np.stack(plans),"stage":stage,"seed":seed,"frame":frame,"digest":root_hash,"restored":restored})
    last_root=frame
   # Natural native approach trajectory. This replaces the symmetric BC mirror
   # only after the first pre-outcome attempt produced zero eligible roots.
   actual=np.zeros((1,2),dtype=dtype);cur=native.current_frame[0]["slots"][:2]
   actual[0,0]=exploratory_approach(cur[0],cur[1],dtype,rng,frame,0);actual[0,1]=exploratory_approach(cur[1],cur[0],dtype,rng,frame,1)
   nxt,done,_=env.step(actual);frames,fid=nxt.copy(),env.frame_id.copy()
   if fid[0]>=0:
    hs.append(native.current_frame[0]["slots"][:2].copy());ha.append(actual[0].copy())
   if len(roots)>=cfg["roots_per_seed"] or done[0]:break
  return roots,rows,fails
 finally:env.close()

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--checkpoint",type=Path,required=True);ap.add_argument("--source-root",type=Path,required=True);ap.add_argument("--protocol",type=Path,default=HERE/"protocol.json");ap.add_argument("--out-dir",type=Path,default=HERE);ap.add_argument("--threads",type=int,default=2);a=ap.parse_args()
 torch.set_num_threads(a.threads);p=json.loads(a.protocol.read_text());sys.path.insert(0,str(a.source_root.resolve()));from meleebot.model import load
 model,ck=load(a.checkpoint,"cpu");allr=[];rows=[];fails=0;coverage={};t0=time.time()
 for split,key in (("fit","fit_seeds"),("evaluation","evaluation_seeds")):
  for i,seed in enumerate(p["splits"][key]):
   rr,ro,f=collect(model,ck,a.source_root,seed,p["splits"]["stages_alternate"][i%2],{"split":split,"roots_per_seed":p["root_filter_causal"]["roots_per_seed"]})
   base=len(allr)
   for row in ro:row["root_index"]+=base
   allr+=rr;rows+=ro;fails+=f;coverage[str(seed)]=len(rr)
 if not allr:raise RuntimeError("no natural eligible roots")
 a.out_dir.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(a.out_dir/"dataset.npz",history_slots=np.stack([x["history_slots"] for x in allr]),history_actions=np.stack([x["history_actions"] for x in allr]),candidate_plans=np.stack([x["candidate_plans"] for x in allr]),stage=np.asarray([x["stage"] for x in allr],np.int64),seed=np.asarray([x["seed"] for x in allr],np.int64),frame=np.asarray([x["frame"] for x in allr],np.int64))
 (a.out_dir/"rows.jsonl").write_text("".join(json.dumps(x,separators=(",",":"))+"\n" for x in rows))
 result={"schema":"fox_e1_firsthit_v2_history_result.v1","started_epoch":t0,"finished_epoch":time.time(),"coverage_roots_per_seed":coverage,"roots":len(allr),"candidate_rows":len(rows),"outcomes":dict(Counter(x["outcome"] for x in rows)),"identity_failures":fails,
  "shapes":{"history_slots":list(np.stack([x["history_slots"] for x in allr]).shape),"history_actions":list(np.stack([x["history_actions"] for x in allr]).shape),"candidate_plans":list(np.stack([x["candidate_plans"] for x in allr]).shape)},
  "fields":{"history_slots":list(allr[0]["history_slots"].dtype.names),"history_actions":list(allr[0]["history_actions"].dtype.names)},
  "hashes":{"protocol":sha(a.protocol),"protocol_amendment":sha(HERE/"protocol_amendment.json"),"protocol_amendment_2":sha(HERE/"protocol_amendment_2.json"),"protocol_amendment_3":sha(HERE/"protocol_amendment_3.json"),"code":sha(Path(__file__)),"checkpoint":sha(a.checkpoint)},"checkout":{"melee_llm":git_info(a.source_root.parent)},"runtime":{"platform":platform.platform(),"torch":torch.__version__,"threads":a.threads,"device":"cpu"}}
 (a.out_dir/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n");print(json.dumps({k:result[k] for k in ("roots","candidate_rows","outcomes","identity_failures","coverage_roots_per_seed")},sort_keys=True))
if __name__=="__main__":main()
