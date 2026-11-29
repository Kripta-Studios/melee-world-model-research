#!/usr/bin/env python3
"""Tie-corrected diagnostic reanalysis of the already-opened exploratory seeds."""
import argparse,json,sys
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from run import Ranker,dataset,evaluate,evaluate_initial,summarize
EI=HERE.parent/"expert_iteration";sys.path.insert(0,str(EI))
from pilot_v3 import NetV3

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--initial",type=Path,required=True)
    p.add_argument("--dynamics",type=Path,required=True);p.add_argument("--no-dynamics",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    initial=NetV3();initial.load_state_dict(torch.load(a.initial,weights_only=True));initial.eval();opponent=NetV3();opponent.load_state_dict(initial.state_dict());opponent.eval()
    dyn=Ranker();dyn.load_state_dict(torch.load(a.dynamics,weights_only=True));dyn.eval();nodyn=Ranker();nodyn.load_state_dict(torch.load(a.no_dynamics,weights_only=True));nodyn.eval()
    pre=dataset(initial,opponent,101000,64,a.source,2);natural=dataset(initial,opponent,102000,32,a.source,8)
    pool=dataset(initial,opponent,102200,128,a.source,8);support=[r for r in pool if r["support"]>=.05]
    evaluations={}
    for split,rows in (("natural",natural),("support",support)):
        evaluations[split]={"dynamics":evaluate(dyn,rows,initial),"no_dynamics":evaluate(nodyn,rows,initial),"initial_policy":evaluate_initial(rows,initial)}
        evaluations[split]["summary"]={k:summarize(v) for k,v in evaluations[split].items() if k!="summary"}
    censored=sum(sum(r["next_censored"]) for r in pre);total=len(pre)*8
    result={"schema":"fox_contact_e1_representation_reanalysis.v1","same_opened_seeds":True,
      "not_a_confirmation":True,"full_game_excluded":True,"stock_loss_label":"opponent stock loss without simultaneous own loss; may include SD",
      "dynamics_target":{"horizon_frames":36,"response_branch":"branch 0 only","censored":censored,"total":total,
                         "censored_excluded_from_claims":True},"counts":{"natural":len(natural),"support_pool":len(pool),"support":len(support)},
      "evaluations":evaluations,"verdict":"exploratory no-go; do not open fresh confirmation seeds"}
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({"censored":censored,"total":total,"summary":{s:evaluations[s]["summary"] for s in evaluations}},sort_keys=True))
if __name__=="__main__":main()
