#!/usr/bin/env python3
import hashlib,json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    manifest=json.loads((HERE/"manifest.json").read_text())
    for name,expected in manifest["artifacts"].items():assert sha(HERE/name)==expected,name
    x=json.loads((HERE/"pilot/result.json").read_text());assert x["schema"]=="fox_contact_e1_representation.v1"
    corrected=json.loads((HERE/"pilot/reanalysis.json").read_text())
    assert corrected["schema"]=="fox_contact_e1_representation_reanalysis.v1"
    assert corrected["same_opened_seeds"] and corrected["not_a_confirmation"] and corrected["full_game_excluded"]
    assert corrected["dynamics_target"]["censored"]==24 and corrected["dynamics_target"]["total"]==512
    sets={name:set(values) for name,values in x["seeds"].items()}
    names=list(sets)
    for i,left in enumerate(names):
        for right in names[i+1:]:assert sets[left].isdisjoint(sets[right]),(left,right)
    assert x["counts"]=={"full_games":16,"natural":32,"pretrain":64,"support_eligible":38,"support_pool":128,"train":64}
    assert len(x["full_games"])==16 and [g["seed"] for g in x["full_games"]]==x["seeds"]["natural"][:16]
    for split,n in (("natural",32),("support",38)):
        ev=x["evaluations"][split]
        assert all(len(ev[arm])==n for arm in ("dynamics","no_dynamics","initial_policy"))
    overlap=manifest["smoke_overlap"]
    assert overlap["inspected_before_pilot"] and overlap["pretrain"]==overlap["train"]==overlap["natural"]==8
    assert manifest["invalidated_original_fields"]==["evaluations.*.top1","evaluations.*.rank_corr","full_games"]
    print("PASS: E1 original/corrected hashes, seeds, counts, invalidation and overlap receipt")
if __name__=="__main__":main()

