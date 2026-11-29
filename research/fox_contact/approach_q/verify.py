#!/usr/bin/env python3
import argparse, hashlib, json
from pathlib import Path

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument("--root",type=Path,required=True); p.add_argument("--out",type=Path,required=True); a=p.parse_args()
    r=json.loads((a.root/"result.json").read_text())
    assert r["schema"]=="fox_contact_approach_q.v1" and len(r["arms"])==6
    assert len(r["rows"])==24 and all(len(v)==5 for v in r["weights"].values())
    forbidden={"opponent_action","opponent_buttons","opponent_stick","faynt_action","target_action"}
    def walk(x):
        if isinstance(x,dict):
            assert not (set(x)&forbidden)
            for v in x.values(): walk(v)
        elif isinstance(x,list):
            for v in x: walk(v)
    walk(r)
    assert all(set(x) >= {"safe_close_openings","stocks_taken","return"} for x in r["rows"])
    e=json.loads((a.root/"evaluation.json").read_text())
    assert e["schema"]=="fox_contact_approach_q_eval.v1" and e["candidate"]["games"]==4
    assert e["candidate"]["safe_close_openings"] == 3
    assert e["ground_control"]["safe_close_openings"] == 0
    assert e["candidate"]["stocks_taken"] == e["ground_control"]["stocks_taken"] == 0
    long=json.loads((a.root/"evaluation_long.json").read_text())
    assert long["fresh_seeds"] == [71263100, 71263101]
    assert long["candidate"]["safe_close_openings"] == 3
    assert long["ground_control"]["safe_close_openings"] == 1
    assert long["candidate"]["stocks_taken"] == long["ground_control"]["stocks_taken"] == 0
    policy=json.loads((a.root/"policy.json").read_text())
    assert policy["training_result_sha256"] == sha(a.root/"result.json")
    assert policy["candidate_checkpoint_sha256"] == r["identity"]["candidate_checkpoint_sha256"]
    safety=json.loads((a.root/"safety_result.json").read_text())
    prereg=json.loads((a.root/"safety_prereg.json").read_text())
    assert safety["preregistered_seeds"] == prereg["design"]["seeds"]
    assert safety["promotion_gate_pass"] is True and safety["contact_retention"] >= .8
    assert safety["safe_exit"]["reply_damage_per_opening"] < safety["baseline"]["reply_damage_per_opening"]
    assert safety["safe_exit"]["stocks_taken"] == safety["baseline"]["stocks_taken"] == 0
    out={"status":"PASS","schema":"fox_contact_approach_q_verify.v1","result_sha256":sha(a.root/"result.json"),
         "code_sha256":{n:sha(a.root/n) for n in ("train.py","evaluate.py","safety_eval.py","adapter.py")},
         "artifact_sha256":{"policy.json":sha(a.root/"policy.json"),"evaluation.json":sha(a.root/"evaluation.json"),
                            "evaluation_long.json":sha(a.root/"evaluation_long.json"),
                            "safety_prereg.json":sha(a.root/"safety_prereg.json"),
                            "safety_result.json":sha(a.root/"safety_result.json")}}
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n"); print(json.dumps(out,sort_keys=True))
if __name__=="__main__": main()
