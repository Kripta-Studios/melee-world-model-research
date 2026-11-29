#!/usr/bin/env python3
"""Fit compact predicate tree, then correct frequent systematic error leaves."""
from __future__ import annotations
import argparse,hashlib,json,time
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeClassifier,export_text
from research.fox_contact.student.winner import KEYS

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def predict_corrected(m,x,corr):
 p=m.predict(x).astype(int);leaf=m.apply(x)
 for q,y in corr.items():p[leaf==q]=y
 return p
def metrics(y,p,src):
 out={"n":len(y),"accuracy":float(np.mean(p==y)),"macro_recall":float(np.mean([np.mean(p[y==c]==c) for c in np.unique(y)])),
      "by_source":{},"by_class":{}}
 for s in np.unique(src):q=src==s;out["by_source"][str(s)]={"n":int(q.sum()),"accuracy":float(np.mean(p[q]==y[q]))}
 for c in np.unique(y):q=y==c;out["by_class"][str(int(c))]={"decision":KEYS[int(c)],"n":int(q.sum()),"recall":float(np.mean(p[q]==c)),"errors":int(np.sum(p[q]!=c))}
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument("samples",type=Path);p.add_argument("out",type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 z=dict(np.load(a.samples));t=time.time();m=DecisionTreeClassifier(max_leaf_nodes=1024,min_samples_leaf=5,class_weight="balanced",random_state=817)
 # Near-threshold states are rare in natural traces but disproportionately
 # determine whether a macro is safe.  A modest, declared weight preserves the
 # replay distribution while making the learned splits resolve those borders.
 sample_weight=np.ones(len(z["train_y"]),np.float64);sample_weight[z["train_source"]=="threshold_challenge"]=1.5
 m.fit(z["train_x"],z["train_y"],sample_weight=sample_weight)
 before=m.predict(z["val_x"]);leaf=m.apply(z["val_x"]);corr={};audit=[]
 for q in np.unique(leaf):
  ix=leaf==q;pred=int(before[ix][0]);count=Counter(z["val_y"][ix]);truth,n=count.most_common(1)[0];purity=n/int(ix.sum())
  if int(truth)!=pred and n>=10 and purity>=.55:
   corr[int(q)]=int(truth);audit.append({"leaf":int(q),"support":int(ix.sum()),"corrected_rows":int(n),"purity":float(purity),"from":KEYS[pred],"to":KEYS[int(truth)]})
 after=predict_corrected(m,z["val_x"],corr);tr=m.tree_
 artifact=a.out/"predicate_student.npz"
 np.savez_compressed(artifact,children_left=tr.children_left,children_right=tr.children_right,feature=tr.feature,threshold=tr.threshold,
  value=tr.value[:,0,:],classes=m.classes_,correction_leaf=np.asarray(list(corr),np.int64),correction_class=np.asarray(list(corr.values()),np.int64),
  feature_names=z["feature_names"],decision_keys=np.asarray(KEYS),teacher_sha256=np.asarray("79909b26d6f69f695a0f314b2a1648d5b92aafa4b49fc5aa54a12001dbf93155"))
 (a.out/"tree_preview.txt").write_text(export_text(m,feature_names=list(z["feature_names"]),max_depth=8,decimals=3))
 result={"schema":"fox-contact-predicate-student-result.v1","contains_test":False,"teacher_sha256":"79909b26d6f69f695a0f314b2a1648d5b92aafa4b49fc5aa54a12001dbf93155",
  "model":{"kind":"balanced CART plus validation decision-list leaf corrections","nodes":int(tr.node_count),"leaves":int(tr.n_leaves),"depth":int(tr.max_depth),"features":len(z["feature_names"]),"threshold_challenge_weight":1.5,"artifact":"predicate_student.npz","sha256":sha(artifact)},
  "before_correction":metrics(z["val_y"],before,z["val_source"]),"after_correction":metrics(z["val_y"],after,z["val_source"]),
  "leaf_corrections":audit,"elapsed_seconds":time.time()-t,"validation_is_test":False,
  "guardrails":["No teacher decision/logit is a feature.","Validation tunes leaf corrections and is not final test.","Runtime retains frozen Duelist Executor(reflexes=True) flow."]}
 (a.out/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n");print(json.dumps({"before":result["before_correction"]["accuracy"],"after":result["after_correction"]["accuracy"],"macro":result["after_correction"]["macro_recall"],"corrections":len(audit),"sha256":sha(artifact)}))
if __name__=="__main__":main()
