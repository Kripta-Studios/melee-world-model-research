#!/usr/bin/env python3
"""Teacher/student shadow report on held validation and reused losing replays."""
from __future__ import annotations
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from research.fox_contact.student.winner import KEYS
from research.fox_contact.predicate_student.replica import predict
def block(y,p):
 c=Counter((KEYS[int(a)],KEYS[int(b)]) for a,b in zip(y,p) if a!=b)
 return {"n":len(y),"accuracy":float(np.mean(y==p)),"top_disagreements":[{"n":n,"teacher":a,"student":b} for (a,b),n in c.most_common(20)]}
def main():
 q=argparse.ArgumentParser();q.add_argument("samples",type=Path);q.add_argument("artifact",type=Path);q.add_argument("--out",type=Path,required=True);a=q.parse_args();z=dict(np.load(a.samples));w=dict(np.load(a.artifact,allow_pickle=False));tp=predict(w,z["train_x"]);vp=predict(w,z["val_x"])
 d=z["train_source"]=="dagger_student_dolphin";out={"schema":"fox-contact-predicate-shadow.v1","validation":block(z["val_y"],vp),"losing_student_replays_training_readback":block(z["train_y"][d],tp[d]),"note":"DAgger losing replay rows are training readback, not held-out evidence."}
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n");print(json.dumps({"validation":out["validation"]["accuracy"],"dagger_readback":out["losing_student_replays_training_readback"]["accuracy"]}))
if __name__=="__main__":main()
