#!/usr/bin/env python3
"""Post-hoc interleaved same-root feature ablation for the frozen v3 snapshot."""
import argparse, hashlib, json, platform
from pathlib import Path
import torch

from pilot_v3 import NetV3, target_quality


class Masked(torch.nn.Module):
    def __init__(self, net, indices):
        super().__init__(); self.net, self.indices = net, tuple(indices)
    def forward(self, x):
        x = x.clone(); x[..., self.indices] = 0
        return self.net(x)


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(); p.add_argument("--source",type=Path,required=True)
    p.add_argument("--snapshot",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    p.add_argument("--sims",type=int,default=8); a=p.parse_args()
    full=NetV3(); full.load_state_dict(torch.load(a.snapshot,weights_only=True)); full.eval()
    opponent=NetV3(); torch.manual_seed(96001); opponent=NetV3().eval()
    arms={"full":full,"no_action_phase":Masked(full,(18,19,20)),
          "geometry_only":Masked(full,range(6,22))}
    rows=[]
    for i,seed in enumerate(range(96400,96408)):
        stage=(31,32)[i%2]; side=i%2
        for arm,net in arms.items():
            q=target_quality(net,opponent,seed,stage,a.source,a.sims,side)
            q["arm"]=arm; rows.append(q)
    result={"schema":"fox_contact_expert_iteration_v3_ablation.v1",
      "snapshot_sha256":sha(a.snapshot),"seeds":list(range(96400,96408)),
      "same_root_interleaved":True,"sims":a.sims,
      "arms":{"full":"all 22 public features","no_action_phase":"zero action_id/action_frame",
              "geometry_only":"zero velocity through stage edge (indices 6..21)"},
      "rows":rows,"runtime":{"platform":platform.platform(),"torch":torch.__version__},
      "limits":["post-hoc zero ablation can be out of distribution","120-frame backed return, not game outcome"]}
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({arm:{"mean_guided":sum(r["guided"]["value"] for r in rows if r["arm"]==arm)/8}
                      for arm in arms},sort_keys=True))
if __name__=="__main__": main()
