"""Strip private run metadata while preserving an upstream-compatible policy."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from meleebot import features as fe
from meleebot.model import HEADS, load, save

def file_sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def state_sha(model):
    h=hashlib.sha256()
    for n,v in sorted(model.state_dict().items()):
        a=v.detach().cpu().contiguous().numpy(); h.update(n.encode()); h.update(str(a.dtype).encode())
        h.update(np.asarray(a.shape,np.int64).tobytes()); h.update(a.tobytes())
    return h.hexdigest()
def batch(context):
    b=dict(num=torch.zeros(2,context,fe.NUM),actions=torch.zeros(2,context,2,dtype=torch.long),
      **{k:torch.zeros(2,dtype=torch.long) for k in ("delay","me_char","opp_char","stage","rank")},
      win=torch.full((2,),2,dtype=torch.long))
    for h in HEADS: b[h]=torch.zeros(2,context,dtype=torch.long)
    return b
def main():
    p=argparse.ArgumentParser(); p.add_argument("raw"); p.add_argument("release"); p.add_argument("--kind",choices=["step0","step1000"],required=True); a=p.parse_args()
    raw,ck=load(a.raw,"cpu"); release=Path(a.release); release.parent.mkdir(parents=True,exist_ok=True)
    extra={"step":int(ck.get("step",0)),"seed":0,"ranks":ck.get("ranks") or {"UNKNOWN":1},
      "random_init":a.kind=="step0","teacher_checkpoint":None,"external_weights":[],
      "provenance_id":"own-fox-expanded-v1","data_id":"e1-train2199-val333-no-test",
      "source_commit":"f274f930508af32498912d4583ed6040c7d196b9"}
    if a.kind=="step0": extra["initial_state_sha256"]=ck["initial_state_sha256"]
    save(release,raw,extra); public,pubck=load(release,"cpu")
    ss1,ss2=state_sha(raw),state_sha(public); b=batch(raw.config.context)
    with torch.inference_mode():
      y1=raw(b); y2=public(b)
    exact=all(torch.equal(x,z) for x,z in zip(y1,y2))
    if ss1!=ss2 or not exact: raise SystemExit("release equivalence failed")
    forbidden=("C:\\Users\\","D:\\","/Users/")
    # Scan deserialized metadata, not tensor/archive bytes (random tensor bytes can
    # coincidentally contain a three-byte drive prefix).
    metadata={k:v for k,v in pubck.items() if k!="state"}
    if any(x in repr(metadata) for x in forbidden): raise SystemExit("private path in release metadata")
    rec={"schema":"own-fox-release-export-v1","kind":a.kind,"path":release.name,
      "raw_checkpoint_sha256":file_sha(a.raw),"release_checkpoint_sha256":file_sha(release),
      "state_sha256":ss2,"state_identical":True,"cpu_logits_bit_exact":exact,"private_path_scan":"pass",
      "step":pubck["step"],"random_init":pubck["random_init"],"teacher_checkpoint":None,"external_weights":[]}
    release.with_suffix(".json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rec))
if __name__=="__main__": main()
