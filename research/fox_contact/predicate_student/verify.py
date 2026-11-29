#!/usr/bin/env python3
"""Offline artifact, per-class and fresh-replica verifier."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 result=json.loads((HERE/"result.json").read_text());rep=json.loads((HERE/"replica/replica_result.json").read_text());man=json.loads((HERE/"dataset_manifest.json").read_text());w=dict(np.load(HERE/"predicate_student.npz",allow_pickle=False))
 assert sha(HERE/"predicate_student.npz")==result["model"]["sha256"]==rep["artifact_sha256"]
 assert man["teacher_sha256"]==result["teacher_sha256"]==str(w["teacher_sha256"])
 assert len(w["feature_names"])==55 and len(w["decision_keys"])==16
 assert result["after_correction"]["accuracy"]>=.97 and result["after_correction"]["macro_recall"]>=.96
 assert rep["accuracy"]>=.97 and rep["macro_recall"]>=.95
 assert rep["by_source"]["fresh_threshold_gap"]["accuracy"]>=.93
 present={int(k) for k in rep["by_class"]};assert present==set(range(16))-{2}
 assert min(v["recall"] for v in rep["by_class"].values())>=.83
 freeze=json.loads((HERE/"freeze.json").read_text())
 for rel,digest in freeze["files"].items():assert sha(HERE/rel)==digest,(rel,sha(HERE/rel),digest)
 print(json.dumps({"status":"PASS","artifact_sha256":sha(HERE/"predicate_student.npz"),"validation_accuracy":result["after_correction"]["accuracy"],"fresh_replica_accuracy":rep["accuracy"],"classes_verified":len(present),"absent_class":2}))
if __name__=="__main__":main()
