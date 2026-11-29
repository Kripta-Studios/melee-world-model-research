#!/usr/bin/env python3
"""Counterfactual KO support from shared deterministic natural prefixes."""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np, torch

ARMS=("backbone","usmash","shine","bair","uair","edge_bair")
BUTTON_B,BUTTON_X=0x0200,0x0400

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def branch_action(row,arm,p,dx):
    if arm=="wait_bair":
        if p<12:
            out=row.copy(); out["main_x"]=out["main_y"]=out["c_x"]=out["c_y"]=0; out["buttons"]=0; out["l"]=out["r"]=0; return out
        return branch_action(row,"bair",p-12,dx)
    if arm=="wait_shine":
        if p<12:
            out=row.copy(); out["main_x"]=out["main_y"]=out["c_x"]=out["c_y"]=0; out["buttons"]=0; out["l"]=out["r"]=0; return out
        return branch_action(row,"shine",p-12,dx)
    if arm=="shine_bair": return branch_action(row,"shine" if p<14 else "bair",p if p<14 else p-14,dx)
    if arm=="bair_shine": return branch_action(row,"bair" if p<14 else "shine",p if p<14 else p-14,dx)
    out=row.copy(); toward=80 if dx>=0 else -80
    out["main_x"],out["main_y"]=np.int8(toward),np.int8(0); out["c_x"]=out["c_y"]=0
    out["buttons"]=0; out["l"]=out["r"]=0; q=p%14
    if arm=="usmash": out["c_y"]=np.int8(80 if 2<=q<6 else 0)
    elif arm=="shine":
        out["main_y"]=np.int8(-80 if q<4 else 0); out["buttons"]=np.uint16(BUTTON_B if q<4 else (BUTTON_X if q in (5,6) else 0))
    elif arm=="bair":
        out["buttons"]=np.uint16(BUTTON_X if q<2 else 0); out["c_x"]=np.int8(-toward if 4<=q<8 else 0)
    elif arm=="uair":
        out["buttons"]=np.uint16(BUTTON_X if q<2 else 0); out["c_y"]=np.int8(80 if 4<=q<8 else 0)
    elif arm=="edge_bair":
        out["main_x"]=np.int8(toward if q<5 else -toward); out["buttons"]=np.uint16(BUTTON_X if q in (3,4) else 0)
        out["c_x"]=np.int8(-toward if 6<=q<10 else 0)
    return out

def run_one(source, checkpoint, approach_weights, variant, seed, side, arm, root_target, max_prefix=3600, horizon=240,
            root_mode="edge_or_high"):
    from meleebot.model import load
    from meleebot.rl import env as E
    from meleebot.rl.env import SelfPlay,to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS
    from farm.common import Frame
    from farm.faynt import FayntBrain
    from research.fox_contact.approach_q.train import QEntrySelector
    fox=CHARACTERS.index("FOX")
    class Fixed(SelfPlay):
        def _configure(self,ids):
            cfg=[]
            for lane0 in ids:
                lane=int(lane0); self._next_stage[lane]=E.fe.STAGE_INDEX[31]; self._next_chars[lane]=(fox,fox); self.games+=1
                cfg.append(self.msl.MatchConfig(stage=31,seed=seed,max_frame=max_prefix+horizon+30,
                    players=tuple(self.msl.PlayerConfig(int(E.INTERNAL[fox]),controller_port=p) for p in range(2))))
            self.env.configure_matches(cfg,env_ids=np.asarray(ids))
    # Loading per branch is deliberate: Actor cache and sampling state restart exactly.
    torch.manual_seed(seed*1009+side*101+17); np.random.seed(seed)
    model,ck=load(checkpoint,"cpu"); model.eval().requires_grad_(False)
    env=Fixed(1,seed=0,max_frame=max_prefix+horizon+30)
    actor=Actor(model,ck,[0],side,delay=0,rank="UNKNOWN",win=None,temperature=1.,device="cpu",graphs=False)
    faynt=FayntBrain(f"faynt:{variant},temperature=1",[(0,2 if side==0 else 1)],seed=seed*1009+991,check=False,graph=False)
    torch.manual_seed(seed*1009+side*101+17)
    inputs=np.zeros((1,2),env.env.raw_action_view.dtype["players"].base)
    previous=np.zeros(1,dtype=env.env.raw_action_view.dtype); frames,frame_id=env.frames.copy(),env.frame_id.copy()
    last_done=np.zeros(1,bool); has_input=np.zeros(1,bool); selector=QEntrySelector(["approach_q"],[side],approach_weights,[True],[True])
    prefix=hashlib.sha256(); root=None; branch_frames=0; dealt180=taken180=dealt240=taken240=0.; ko180=ko240=False
    root_stocks=None; last_safe=-1000; elapsed=0
    try:
        for _ in range(max_prefix+horizon+900):
            start=frame_id==0; active=(frame_id>=0)&~last_done
            chars=env.chars if side==0 else env.chars[:,::-1]
            choice=actor.act(actor.tokens(frames[:,side],start,chars,env.stage),start,active)
            own=to_inputs(choice,actor.centers,np.zeros(1,dtype=inputs.dtype))
            selected=selector.apply(frames,own,active)
            me,opp=frames[0,side]["me"],frames[0,side]["opp"]
            gap=abs(float(opp["pos"][0]-me["pos"][0])); edge_or_high=(float(me["pos"][1])>-4 and (
                (gap<=20 and float(opp["percent"])>=55) or (gap<=22 and abs(float(opp["pos"][0]))>=50 and float(opp["pos"][1])<15)))
            high_edge=(float(me["pos"][1])>-4 and gap<=25 and float(opp["percent"])>=45 and
                       abs(float(opp["pos"][0]))>=40 and float(opp["pos"][1])<30)
            opportunity=high_edge if root_mode=="high_edge" else edge_or_high
            if root is None and opportunity and (root_target is None or int(frame_id[0])==root_target):
                root={"frame":int(frame_id[0]),"candidate_percent":float(me["percent"]),"opponent_percent":float(opp["percent"]),
                      "candidate_stocks":int(me["stocks"]),"opponent_stocks":int(opp["stocks"]),"gap":gap,
                      "opponent_x":float(opp["pos"][0]),"opponent_y":float(opp["pos"][1])}
                root_stocks=int(opp["stocks"])
                if root_target is None: return {"root":root,"prefix_sha256":prefix.hexdigest()}
            if root is not None and arm!="backbone":
                selected[0]=branch_action(selected[0],arm,branch_frames,float(opp["pos"][0]-me["pos"][0]))
            inputs[0,side]=selected[0]
            ff=Frame(env.env.current_frame,previous,has_input,start,np.ones(1,bool)); rival=faynt.act(ff); inputs[0,1-side]=rival[0]
            if root is None: prefix.update(frames[0].tobytes()); prefix.update(inputs[0].tobytes())
            before=frames[0,side].copy(); out,done,_=env.step(inputs); frames,frame_id=out.copy(),env.frame_id.copy()
            if bool(active[0]):
                elapsed+=1; now=frames[0,side]
                dd=max(float(now["opp"]["percent"])-float(before["opp"]["percent"]),0.); dt=max(float(now["me"]["percent"])-float(before["me"]["percent"]),0.)
                if gap<=18 and dd>0 and dt==0 and elapsed-last_safe>=90: last_safe=elapsed; selector.trigger_safe_exit(0)
                if root is not None:
                    branch_frames+=1
                    if branch_frames<=180: dealt180+=dd; taken180+=dt; ko180|=int(now["opp"]["stocks"])<root_stocks
                    dealt240+=dd; taken240+=dt; ko240|=int(now["opp"]["stocks"])<root_stocks
                    if branch_frames>=horizon or done[0]:
                        return {"root":root,"prefix_sha256":prefix.hexdigest(),"arm":arm,"frames":branch_frames,
                            "ko_by_180":bool(ko180),"ko_by_240":bool(ko240),"damage_dealt_180":dealt180,"damage_taken_180":taken180,
                            "damage_dealt_240":dealt240,"damage_taken_240":taken240,"final_opponent_stocks":int(now["opp"]["stocks"])}
            previous["players"][:,:2]=inputs; has_input[:]=True; last_done=done
            if done[0] or (root is None and int(frame_id[0])>max_prefix): break
        return {"root":None,"prefix_sha256":prefix.hexdigest(),"reason":"no_natural_opportunity"}
    finally: env.close()

def main():
    p=argparse.ArgumentParser(); p.add_argument("--repo",type=Path,required=True); p.add_argument("--source",type=Path,required=True)
    p.add_argument("--brute",type=Path,required=True); p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--approach-model",type=Path,required=True); p.add_argument("--out",type=Path,required=True); p.add_argument("--threads",type=int,default=4); a=p.parse_args()
    for q in (a.repo,a.source/"train",a.brute): sys.path.insert(0,str(q))
    torch.set_num_threads(a.threads); approach=json.loads(a.approach_model.read_text()); rows=[]; groups=[]; t0=time.monotonic()
    seeds={"10M-Base":[91266300,91266301,91266302],"10M-Arena":[91266400,91266401,91266402]}
    for variant,vs in seeds.items():
      for j,seed in enumerate(vs):
        side=j%2; discovery=run_one(a.source,a.checkpoint,approach["weights"],variant,seed,side,"backbone",None)
        if discovery["root"] is None:
            groups.append({"variant":variant,"seed":seed,"candidate_side":side,"supported":False,"reason":discovery["reason"]}); continue
        branch=[]
        for arm in ARMS:
            x=run_one(a.source,a.checkpoint,approach["weights"],variant,seed,side,arm,discovery["root"]["frame"])
            if x["prefix_sha256"]!=discovery["prefix_sha256"]: raise RuntimeError(f"prefix mismatch {variant} {seed} {arm}")
            branch.append(x); rows.append({"variant":variant,"seed":seed,"candidate_side":side,**x})
        groups.append({"variant":variant,"seed":seed,"candidate_side":side,"supported":True,"root":discovery["root"],
                       "prefix_sha256":discovery["prefix_sha256"],"ko_possible_180":any(x["ko_by_180"] for x in branch),
                       "ko_possible_240":any(x["ko_by_240"] for x in branch),"ko_arms_240":[x["arm"] for x in branch if x["ko_by_240"]]})
    supported=[g for g in groups if g["supported"]]
    out={"schema":"fox_contact_ko_support.v1","method":"deterministic full-prefix replay per branch; native sim checkpoint not used because Faynt cache/RNG is external",
         "exactness":{"same_seed_cache_rng_reset_per_branch":True,"prefix_hash_bit_exact_required":True,
                      "native_state_plus_faynt_cache_snapshot":False,"opponent_actions_serialized_as_labels":False},
         "variants":["10M-Base","10M-Arena"],"arms":ARMS,"horizons":[180,240],"groups":groups,"rows":rows,
         "summary":{"natural_roots":len(supported),"requested_roots":6,"ko_possible_180":sum(g["ko_possible_180"] for g in supported),
                    "ko_possible_240":sum(g["ko_possible_240"] for g in supported),
                    "fraction_ko_possible_240":sum(g["ko_possible_240"] for g in supported)/max(len(supported),1),
                    "hit_confirmed_ko_roots_240":sum(any(x["ko_by_240"] and x["damage_dealt_240"]>0 for x in rows if x["variant"]==g["variant"] and x["seed"]==g["seed"]) for g in supported)},
         "seconds":time.monotonic()-t0,"candidate_checkpoint_sha256":sha(a.checkpoint),"approach_policy_sha256":sha(a.approach_model)}
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n"); print(json.dumps(out["summary"],sort_keys=True))
if __name__=="__main__": main()
