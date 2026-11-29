#!/usr/bin/env python3
"""Fresh-seed broad and near-threshold shadow replica."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from research.fox_contact.student.build_winner_dataset import synthetic
from research.fox_contact.predicate_student.build_dataset import challenge
from research.fox_contact.predicate_student.predicates import transform
from research.fox_contact.student.winner import KEYS

def predict(w,x):
 out=[];corr={int(a):int(b) for a,b in zip(w["correction_leaf"],w["correction_class"])}
 for row in x:
  n=0
  while int(w["children_left"][n])!=-1:n=int(w["children_left"][n] if row[int(w["feature"][n])]<=w["threshold"][n] else w["children_right"][n])
  c=int(w["classes"][np.argmax(w["value"][n])]);out.append(corr.get(n,c))
 return np.asarray(out)
def main():
 p=argparse.ArgumentParser();p.add_argument("artifact",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,default=73201);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 rows=synthetic(30000,a.seed);raw=np.stack([r[0] for r in rows]);y=np.asarray([r[1] for r in rows]);cx,cy,kind=challenge(raw,12000,a.seed+1);x=np.concatenate((transform(raw),transform(cx)));yy=np.concatenate((y,cy));src=np.concatenate((np.full(len(y),"fresh_broad"),np.asarray(["fresh_threshold_"+s for s in kind])));w=dict(np.load(a.artifact,allow_pickle=False));pred=predict(w,x)
 by={}
 for s in np.unique(src):q=src==s;by[str(s)]={"n":int(q.sum()),"accuracy":float(np.mean(pred[q]==yy[q]))}
 cls={str(int(c)):{"decision":KEYS[int(c)],"n":int(np.sum(yy==c)),"recall":float(np.mean(pred[yy==c]==c))} for c in np.unique(yy)}
 np.savez_compressed(a.out/"replica_predictions.npz",features=x,teacher=yy,prediction=pred,source=src)
 result={"schema":"fox-contact-predicate-replica.v1","seed":a.seed,"challenge_seed":a.seed+1,"contains_test":False,"n":len(yy),"accuracy":float(np.mean(pred==yy)),"macro_recall":float(np.mean([v["recall"] for v in cls.values()])),"by_source":by,"by_class":cls,"artifact_sha256":hashlib.sha256(a.artifact.read_bytes()).hexdigest()}
 (a.out/"replica_result.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n");print(json.dumps({"accuracy":result["accuracy"],"macro":result["macro_recall"],"by_source":by}))
if __name__=="__main__":main()
