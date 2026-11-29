"""Fit/export a portable decision tree for the discontinuous winning teacher."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from research.fox_contact.student.winner import KEYS
def metrics(m,x,y,src):
 p=m.predict(x); out={"n":len(y),"accuracy":float((p==y).mean()),"by_source":{str(s):{"n":int((src==s).sum()),"accuracy":float((p[src==s]==y[src==s]).mean())} for s in np.unique(src)}}
 out["by_class"]={str(i):{"n":int((y==i).sum()),"accuracy":float((p[y==i]==y[y==i]).mean())} for i in range(len(KEYS)) if (y==i).any()};return out
def main():
 p=argparse.ArgumentParser();p.add_argument("samples",type=Path);p.add_argument("out",type=Path);p.add_argument("--depth",type=int,default=30);p.add_argument("--teacher-sha",default="125c7e7e53f3cf626fe67c71c8bf5d8245b14c577cb839b664b85352d19290d9");a=p.parse_args();d=dict(np.load(a.samples));t=time.time();m=DecisionTreeClassifier(max_depth=a.depth,class_weight="balanced",random_state=20261129);m.fit(d["train_x"],d["train_y"]);a.out.mkdir(parents=True,exist_ok=True);tr=m.tree_;np.savez_compressed(a.out/"winner_tree.npz",children_left=tr.children_left,children_right=tr.children_right,feature=tr.feature,threshold=tr.threshold,value=tr.value[:,0,:],classes=m.classes_);res={"schema":"fox-contact-winning-student-tree-v1","contains_test":False,"teacher_sha256":a.teacher_sha,"random_initialization":True,"nodes":int(tr.node_count),"depth":int(tr.max_depth),"elapsed_seconds":time.time()-t,"train":metrics(m,d["train_x"],d["train_y"],d["train_source"]),"validation":metrics(m,d["val_x"],d["val_y"],d["val_source"]),"validation_is_test":False};(a.out/"winner_tree_result.json").write_text(json.dumps(res,indent=2)+"\n");print(json.dumps(res))
if __name__=="__main__":main()
