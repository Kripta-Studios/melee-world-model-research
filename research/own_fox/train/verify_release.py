"""Independent raw-vs-public checkpoint equivalence with a nonzero probe."""
import argparse, hashlib, json
from dataclasses import asdict
from pathlib import Path
import torch
from meleebot import features as fe
from meleebot.model import HEADS, load

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument("raw"); p.add_argument("release"); p.add_argument("out"); a=p.parse_args()
    m1,c1=load(a.raw,"cpu"); m2,c2=load(a.release,"cpu"); g=torch.Generator().manual_seed(20261129); B,T=2,17
    b={"num":torch.randn(B,T,fe.NUM,generator=g),"actions":torch.randint(0,64,(B,T,2),generator=g),
       "delay":torch.tensor([0,12]),"me_char":torch.tensor([2,2]),"opp_char":torch.tensor([2,17]),
       "stage":torch.tensor([0,5]),"rank":torch.tensor([0,0]),"win":torch.tensor([2,2])}
    for h,n in zip(HEADS,(3,9,40,32)): b[h]=torch.randint(0,n,(B,T),generator=g)
    with torch.inference_mode(): y1=m1(b); y2=m2(b)
    exact=all(torch.equal(x,z) for x,z in zip(y1,y2)); ih=hashlib.sha256(); oh=hashlib.sha256()
    for k in sorted(b): ih.update(k.encode()); ih.update(b[k].numpy().tobytes())
    for x in y2: oh.update(x.numpy().tobytes())
    rec={"schema":"own-fox-release-verification-v1","raw_sha256":sha(a.raw),"release_sha256":sha(a.release),
      "config_identical":asdict(m1.config)==asdict(m2.config),"config":asdict(m2.config),
      "ranks_identical":c1.get("ranks")==c2.get("ranks"),"ranks":c2.get("ranks"),
      "step_identical":c1.get("step")==c2.get("step"),"step":c2.get("step"),
      "seed":c2.get("seed"),"deployment_conditions":{"rank":"UNKNOWN","win":None,"delay_range":[0,12]},
      "probe_seed":20261129,"probe_input_sha256":ih.hexdigest(),"probe_logits_sha256":oh.hexdigest(),
      "cpu_logits_bit_exact":exact,"complete_heads":list(HEADS)==["shoulder","cstick","stick","buttons"]}
    if not all((rec["config_identical"],rec["ranks_identical"],rec["step_identical"],exact,rec["complete_heads"])):
      raise SystemExit(json.dumps(rec))
    Path(a.out).write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8"); print(json.dumps(rec))
if __name__=="__main__": main()
