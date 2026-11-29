#!/usr/bin/env python3
"""Generate exploratory exact same-root first-hit branches with reactive scripts."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e2_branch_cost"))
from benchmark import PortableMatch
from melee_brute import A,B,R,X,Z,fox,pad

CANDIDATES=[("wait",pad()),("approach",pad(x=80)),("jab",pad(A)),
            ("approach_jab",pad(A,x=80)),("shine",pad(B,y=-80)),
            ("hop",pad(X)),("shield",pad(R,r=255)),("grab",pad(Z))]

def digest(x): return hashlib.sha256(x).hexdigest()
def reactive(me,opp):
    dx=float(opp["pos_x"]-me["pos_x"])
    return pad(x=80 if dx>0 else -80) if abs(dx)>5 else pad(A)
def event(root,cur,side):
    return float(cur[side]["percent"])>float(root[side]["percent"])+1e-4 or int(cur[side]["stocks"])<int(root[side]["stocks"])
def outcome(root,seq):
    own=opp=None
    for i,s in enumerate(seq,1):
        if own is None and event(root,s,0):own=i
        if opp is None and event(root,s,1):opp=i
        if own is not None and opp is not None:break
    if own is None and opp is None:return "no_event",own,opp
    if own==opp:return "tie",own,opp
    if opp is not None and (own is None or opp<own):return "own_first",own,opp
    return "received_first",own,opp
def root_features(p):
    a,b=p; dx=float(b["pos_x"]-a["pos_x"]); dy=float(b["pos_y"]-a["pos_y"])
    return {"dx":dx,"dy":dy,"own_y":float(a["pos_y"]),"opp_y":float(b["pos_y"]),
      "own_percent":float(a["percent"]),"opp_percent":float(b["percent"]),
      "own_action":int(a["action_id"]),"opp_action":int(b["action_id"]),
      "own_on_ground":int(a["on_ground"]),"opp_on_ground":int(b["on_ground"]),
      "own_facing":int(a["facing"]),"opp_facing":int(b["facing"])}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir",required=True); ap.add_argument("--out",type=Path,required=True); a=ap.parse_args()
    rows=[]; failures=0; seeds={"fit":range(6326112901,6326112909),"evaluation":range(6426112901,6426112909)}
    for split,ss in seeds.items():
      for seed in ss:
       for gap in (2.0,5.0,8.0,11.5):
        for hop in (0,3,6,9):
         native_seed=seed & 0xffffffff
         m=PortableMatch("FOX","FOX","FINAL_DESTINATION",seed=native_seed,data_dir=a.data_dir)
         try:
          root=fox.corner(m,gap=gap,hop=hop); m.load(root); roundtrip=m.save()==root
          p=m.players(); rid=f"{split}:{seed}:{gap}:{hop}"; root_hash=digest(root); feat=root_features(p)
          for name,first in CANDIDATES:
           m.load(root); seq=[]
           for frame in range(90):
            me,opp=m.players(); own_pad=first if frame<3 else reactive(me,opp); opp_pad=reactive(opp,me)
            m.step(own_pad,opp_pad); seq.append(tuple(x.copy() for x in m.players()))
           label,oe,pe=outcome(p,seq)
           rows.append({"root_id":rid,"split":split,"seed":seed,"gap":gap,"hop":hop,"candidate":name,
             "native_seed_uint32":native_seed,"candidate_index":len([x for x in rows if x["root_id"]==rid]),"root_sha256":root_hash,
             "root_features":feat,"native_action":list(first),"outcome":label,"own_event_frame":oe,"opp_event_frame":pe,
             "root_roundtrip_exact":roundtrip})
          m.load(root); failures+=int(m.save()!=root or not roundtrip)
         finally:m.close()
    counts={}
    for r in rows:counts[r["outcome"]]=counts.get(r["outcome"],0)+1
    result={"schema":"fox_e1_reactive_dataset.v1","scope":"post-confirmatory exploratory reactive scripted branches",
      "rows":rows,"summary":{"rows":len(rows),"roots":len(rows)//len(CANDIDATES),"outcomes":counts,"identity_failures":failures},
      "limits":["Reactive scripts are deterministic hand policies, not the learned BC policy.","Scenario roots are constructed contact positions, not naturally sampled neutral positions."]}
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n"); print(json.dumps(result["summary"],sort_keys=True))
if __name__=="__main__":main()
