"""Diagnose V1 shield collapse and V2 threshold-aborted teacher exchanges."""
from __future__ import annotations
import argparse, io, json
from pathlib import Path
import numpy as np, torch
from .train import ATTACK_KEYS, labels

def residual_logits(w,x):
 z=(x-w["mean"])/w["scale"];z=np.tanh(z@w["fc1.weight"].T+w["fc1.bias"]);z=np.tanh(z@w["fc2.weight"].T+w["fc2.bias"]);return z@w["head.weight"].T+w["head.bias"]
def main():
 p=argparse.ArgumentParser();p.add_argument("contact_samples",type=Path);p.add_argument("winner_samples",type=Path);p.add_argument("v1_ts",type=Path);p.add_argument("v2",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
 c=dict(np.load(a.contact_samples));x=c["val_x"];ym=c["val_macro"];yo=c["val_outcome"]
 m=torch.jit.load(io.BytesIO(a.v1_ts.read_bytes()),map_location="cpu");pred=[]
 with torch.inference_mode():
  for i in range(0,len(x),65536):pred.append(m(torch.from_numpy(x[i:i+65536]))[0].argmax(1).numpy())
 pred=np.concatenate(pred);shield=pred==5
 shield_diag={"predicted_fraction":float(shield.mean()),"n":int(shield.sum()),"true_macro_counts":np.bincount(ym[shield],minlength=8).tolist(),
  "outcome_counts":np.bincount(yo[shield],minlength=4).tolist(),"mean_distance_units":float((x[shield,2]*50).mean()),
  "opponent_hitstun_rate":float((x[shield,21]>0).mean()),"previous_shield_rate":float((x[shield,41]>0).mean())}
 d=dict(np.load(a.winner_samples));vx=d["val_x"].astype(np.float32);vy=labels(d["val_y"]);w=dict(np.load(a.v2));lg=residual_logits(w,vx);q=np.exp(lg-lg.max(1,keepdims=True));q/=q.sum(1,keepdims=True);pr=q.argmax(1);cf=q.max(1);t=float(w["threshold"]);teacher=vy>0;proposed=pr>0;emit=proposed&(cf>=t);aborted=proposed&(cf<t)
 def block(mask):return {"n":int(mask.sum()),"teacher_attack_rate":float(teacher[mask].mean()) if mask.any() else 0.,"exact_rate":float((pr[mask]==vy[mask]).mean()) if mask.any() else 0.,"confidence_mean":float(cf[mask].mean()) if mask.any() else 0.}
 residual={"threshold":t,"teacher_attack_states":int(teacher.sum()),"emit":block(emit),"aborted_below_threshold":block(aborted),
  "on_teacher_attack":{"argmax_attack_rate":float(proposed[teacher].mean()),"emit_coverage":float(emit[teacher].mean()),"exact_if_emitted":float((pr[emit&teacher]==vy[emit&teacher]).mean())}}
 out={"schema":"fox-contact-human-extremes-v1","v1_shield":shield_diag,"v2_residual":residual,
  "inference":"V1 shield dominance is a closed-loop distribution/whole-policy failure; V2 wastes capacity detecting opportunities already supplied by the frozen teacher. Train conversion choice conditional on teacher attack states."}
 a.out.write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))
if __name__=="__main__":main()

