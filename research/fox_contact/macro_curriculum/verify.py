#!/usr/bin/env python3
import hashlib,json
from pathlib import Path
import numpy as np
TACTICS=("duelist","approach","nair","usmash","grab","laser","shield","dash_dance")

HERE=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    first=json.loads((HERE/"result_round1.json").read_text()); x=json.loads((HERE/"result.json").read_text())
    assert first["schema"]=="fox_contact_macro_curriculum.v1"
    assert x["schema"]=="fox_contact_macro_curriculum_continuation.v1"
    used=set(first["config"]["dev_seeds"]["10M-Base"]+first["config"]["dev_seeds"]["10M-Arena"])
    used|={r["seed"] for v in first["holdouts"].values() for r in v["roots"]}
    final={r["seed"] for v in x["holdouts"].values() for r in v["roots"]}
    assert used.isdisjoint(final) and len(final)==24
    model=np.load(HERE/"champion.npz",allow_pickle=False)
    assert np.array_equal(model["weights"],np.asarray(x["incumbent_weights"]))
    assert model["tactics"].tolist()==list(TACTICS)
    out={}
    for opp,v in x["holdouts"].items():
        assert len(v["summary"])==2 and all(s["games"]==12 and s["timeouts"]==0 for s in v["summary"])
        roots=v["roots"]
        for root in range(12):
            pair=[g for g in v["games"] if g["root"]==root]
            assert len(pair)==2 and all(g["seed"]==roots[root]["seed"] and g["stage"]==roots[root]["stage"] and
                                        g["port"]==roots[root]["port"] for g in pair)
        out[opp]=v["summary"]
    base=out["10M-Base"]; arena=out["10M-Arena"]
    assert base[1]["wins"]==2>base[0]["wins"]==0 and base[1]["stocks_taken"]>base[0]["stocks_taken"]
    assert arena[1]["wins"]==arena[0]["wins"]==0 and arena[1]["stocks_taken"]<arena[0]["stocks_taken"]
    wins=[g for g in x["holdouts"]["10M-Base"]["games"] if g["candidate"]==1 and g["score"]==1]
    assert {g["seed"] for g in wins}=={893007,893008} and all(not g["timeout"] and g["stocks_opponent"]==0 for g in wins)
    print(json.dumps({"status":"PASS","base_gate":"PASS","arena_gate":"FAIL","holdout":out},sort_keys=True))

if __name__=="__main__": main()
