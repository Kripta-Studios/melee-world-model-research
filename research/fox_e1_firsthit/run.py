#!/usr/bin/env python3
"""Exact paired first-hit branches plus a fit-only no-dynamics ranker."""
from __future__ import annotations

import argparse, hashlib, json, math, platform, sys, time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SEARCH = HERE.parent / "own_fox" / "search"
sys.path.insert(0, str(SEARCH))
from planner import joint_topk

FEATURE_NAMES = [
    "dx", "dy", "distance", "own_y", "opp_y", "own_percent_100",
    "opp_percent_100", "own_vx", "own_vy", "opp_vx", "opp_vy",
    "own_on_ground", "opp_on_ground", "own_facing_right",
    "opp_facing_right", "head_shoulder", "head_cstick", "head_stick",
    "head_buttons", "bc_logp", "dx_x_head_stick", "dy_x_head_cstick",
    "distance_x_head_buttons", "bc_logp_x_distance",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def digest_bytes(x) -> str:
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def decode_pair(to_inputs, centers, dtype, own, opponent):
    out = np.zeros((1, 2), dtype=dtype)
    choices = {h: np.asarray([[own[h], opponent[h]]], dtype=np.int64) for h in own}
    to_inputs(choices, centers, out)
    return out


def features(root, choice, logp: float) -> np.ndarray:
    own, opp = root[0], root[1]
    dx, dy = float(opp["pos_x"]-own["pos_x"]), float(opp["pos_y"]-own["pos_y"])
    dist = math.hypot(dx, dy)
    vx = lambda p: float(p["speed_air_x_self"]+p["speed_ground_x_self"]+p["speed_x_attack"])
    vy = lambda p: float(p["speed_y_self"]+p["speed_y_attack"])
    sh, cs, st, bu = (float(choice[x]) for x in ("shoulder", "cstick", "stick", "buttons"))
    base = [dx, dy, dist, float(own["pos_y"]), float(opp["pos_y"]),
            float(own["percent"])/100, float(opp["percent"])/100,
            vx(own), vy(own), vx(opp), vy(opp), float(own["on_ground"]),
            float(opp["on_ground"]), float(own["facing"]), float(opp["facing"]),
            sh, cs, st, bu, float(logp), dx*st, dy*cs, dist*bu, float(logp)*dist]
    out = np.asarray(base, dtype=np.float64)
    if out.shape != (len(FEATURE_NAMES),) or not np.isfinite(out).all():
        raise ValueError("non-finite or wrong feature vector")
    return out


def heuristic(root, native) -> float:
    """Frozen, endpoint-free approach/attack score."""
    dx = float(root[1]["pos_x"] - root[0]["pos_x"])
    toward = math.copysign(1.0, dx) * float(native["main_x"]) / 127.0 if dx else 0.0
    attackish = float(int(native["buttons"]) != 0 or int(native["c_x"]) != 0 or int(native["c_y"]) != 0)
    return toward + 0.5 * attackish - 0.01 * math.hypot(dx, float(root[1]["pos_y"]-root[0]["pos_y"]))


def classify(root, frames, eps=1e-4):
    own0, opp0 = root[0], root[1]
    own_event = opp_event = None
    for i, slots in enumerate(frames, 1):
        own, opp = slots[0], slots[1]
        if own_event is None and (float(own["percent"]) > float(own0["percent"])+eps or int(own["stocks"]) < int(own0["stocks"])):
            own_event = i
        if opp_event is None and (float(opp["percent"]) > float(opp0["percent"])+eps or int(opp["stocks"]) < int(opp0["stocks"])):
            opp_event = i
        if own_event is not None and opp_event is not None: break
    if own_event is None and opp_event is None: return "no_event", None, None
    if own_event == opp_event: return "tie", own_event, opp_event
    if opp_event is not None and (own_event is None or opp_event < own_event): return "own_first", own_event, opp_event
    return "received_first", own_event, opp_event


def fit_logistic(rows):
    decisive = [r for r in rows if r["outcome"] in ("own_first", "received_first")]
    x = np.stack([r["features"] for r in decisive]); y = np.asarray([r["outcome"] == "own_first" for r in decisive], np.float64)
    roots = Counter(r["root_id"] for r in decisive)
    w = np.asarray([1.0/roots[r["root_id"]] for r in decisive], np.float64)
    mean, scale = x.mean(0), x.std(0); scale[scale < 1e-9] = 1.0
    xt, yt, wt = map(torch.from_numpy, ((x-mean)/scale, y, w))
    beta = torch.zeros(x.shape[1]+1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([beta], lr=1.0, max_iter=200, tolerance_grad=1e-9,
                            tolerance_change=1e-12, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); logits = xt@beta[1:]+beta[0]
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits, yt, reduction="none")*wt).sum()/wt.sum()
        loss = loss + 0.5*(beta[1:]@beta[1:])/wt.sum()
        loss.backward(); return loss
    final_loss = float(opt.step(closure))
    return {"mean": mean, "scale": scale, "beta": beta.detach().numpy(), "loss": final_loss,
            "n_decisive": len(decisive), "n_roots": len(roots)}


def model_score(row, fit):
    z = (row["features"]-fit["mean"])/fit["scale"]
    v = float(fit["beta"][0]+z@fit["beta"][1:])
    return 1/(1+math.exp(-max(-50, min(50, v))))


def pick(cands, key):
    return max(range(len(cands)), key=lambda i: (float(key(cands[i])), cands[i]["logp"], tuple(-x for x in cands[i]["heads"])))


def collect_seed(model, ck, seed, stage_id, cfg, source_root):
    sys.path.insert(0, str(source_root))
    from meleebot.rl.env import SelfPlay, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS
    fox = CHARACTERS.index("FOX")
    max_frame = cfg["warmup_frames"] + cfg["roots_per_seed"]*cfg["root_stride"] + 300
    env = SelfPlay(1, lambda rng, i: (stage_id, fox, fox), seed=seed, max_frame=max_frame, ring=256)
    actors = [Actor(model, ck, [0], side, delay=0, rank="UNKNOWN", win=None,
                    temperature=1.0, device="cpu", graphs=False) for side in (0,1)]
    native = env.env; dtype = native.raw_action_view.dtype["players"].base
    workspace = native.checkpoint(0); frames, frame_id = env.frames.copy(), env.frame_id.copy()
    roots, identity_failures, collected = [], 0, 0
    def restore_root():
        native.rollback(0, workspace)
        if native.t >= native.length:
            native.reset_cursor()
        native.observe()
    try:
        for _ in range(max_frame+900):
            start, active = frame_id == 0, frame_id >= 0; hidden=[]
            for side in (0,1):
                chars = env.chars if side == 0 else env.chars[:, ::-1]
                token=actors[side].tokens(frames[:,side],start,chars,env.stage)
                hidden.append(actors[side].hidden(token,start,active)[0])
            own_raw=joint_topk(model,hidden[0],4); opp=joint_topk(model,hidden[1],1)[0]
            decoded=[]; seen=set()
            for c in own_raw:
                pair=decode_pair(to_inputs,actors[0].centers,dtype,c.choice,opp.choice)
                key=pair[0,0].tobytes()
                if key not in seen: seen.add(key); decoded.append((c,pair[0,0].copy(),pair[0,1].copy()))
            root_frame=int(max(frame_id[0],-1))
            take=(bool(active[0]) and root_frame>=cfg["warmup_frames"] and
                  (root_frame-cfg["warmup_frames"])%cfg["root_stride"]==0 and len(decoded)>=2 and collected<cfg["roots_per_seed"])
            top_pair=decode_pair(to_inputs,actors[0].centers,dtype,own_raw[0].choice,opp.choice)
            if take:
                native.checkpoint(0,out=workspace); root=native.current_frame[0]["slots"][:2].copy()
                root_slots=root.tobytes(); root_digest=digest_bytes(workspace); cand_rows=[]
                for c,action,opp_action in decoded:
                    restore_root()
                    if native.current_frame[0]["slots"][:2].tobytes()!=root_slots: identity_failures+=1
                    seq=[]; pair=np.zeros(2,dtype=dtype)
                    t0=time.perf_counter_ns()
                    for j in range(cfg["horizon_frames"]):
                        if native.t>=native.length: native.reset_cursor()
                        pair[0]=action if j<3 else decoded[0][1]; pair[1]=opp_action
                        native.raw_action_view[native.t]["players"][0,:2]=pair; native.step()
                        seq.append(native.current_frame[0]["slots"][:2].copy())
                    outcome,own_event,opp_event=classify(root,seq)
                    cand_rows.append({"heads":[c.choice[x] for x in ("shoulder","cstick","stick","buttons")],
                        "logp":c.logp,"heuristic":heuristic(root,action),"features":features(root,c.choice,c.logp),
                        "outcome":outcome,"own_event_frame":own_event,"opp_event_frame":opp_event,
                        "branch_latency_ns":time.perf_counter_ns()-t0})
                restore_root()
                final_equal=native.current_frame[0]["slots"][:2].tobytes()==root_slots
                final_digest=digest_bytes(workspace)
                if not final_equal or final_digest!=root_digest: identity_failures+=1
                rid=f"{seed}:{stage_id}:{root_frame}"
                for r in cand_rows:r["root_id"]=rid
                roots.append({"root_id":rid,"seed":seed,"stage_id":stage_id,"frame":root_frame,
                              "root_checkpoint_sha256":root_digest,"final_checkpoint_sha256":final_digest,
                              "root_restored":final_equal,"candidates":cand_rows})
                collected+=1
            inputs=top_pair; next_frames,done,fresh=env.step(inputs); frames,frame_id=next_frames.copy(),env.frame_id.copy()
            if collected>=cfg["roots_per_seed"] or done[0]: break
        return roots, identity_failures
    finally: env.close()


def auc_brier(rows, fit):
    d=[r for r in rows if r["outcome"] in ("own_first","received_first")]
    if not d:return None,None
    y=np.asarray([r["outcome"]=="own_first" for r in d]); p=np.asarray([model_score(r,fit) for r in d])
    pos,neg=p[y],p[~y]
    auc=float(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg))) if len(pos) and len(neg) else None
    return auc,float(np.mean((p-y)**2))


def bootstrap(v1,v2,n=10000):
    rng=np.random.default_rng(20261129); d=np.asarray(v1,float)-np.asarray(v2,float); m=len(d)
    sims=np.mean(d[rng.integers(0,m,size=(n,m))],axis=1)
    return [float(np.quantile(sims,.025)),float(np.quantile(sims,.975))]


def serial_fit(f): return {"feature_names":FEATURE_NAMES,"mean":f["mean"].tolist(),"scale":f["scale"].tolist(),"beta":f["beta"].tolist(),"loss":f["loss"],"n_decisive":f["n_decisive"],"n_roots":f["n_roots"]}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--checkpoint",type=Path,required=True); ap.add_argument("--source-root",type=Path,required=True)
    ap.add_argument("--prereg",type=Path,default=HERE/"prereg.json"); ap.add_argument("--out",type=Path,default=HERE/"result.json"); ap.add_argument("--threads",type=int,default=2)
    a=ap.parse_args(); torch.set_num_threads(a.threads)
    prereg=json.loads(a.prereg.read_text()); split=prereg["splits"]; sim=prereg["simulator"]
    cfg={**split,**sim}; sys.path.insert(0,str(a.source_root.resolve())); from meleebot.model import load
    model,ck=load(a.checkpoint,"cpu"); all_roots=[]; failures=0; started=time.time()
    for group,seeds in (("fit",split["fit_seeds"]),("evaluation",split["evaluation_seeds"])):
        for i,seed in enumerate(seeds):
            roots,f=collect_seed(model,ck,seed,[31,32][i%2],cfg,a.source_root.resolve()); failures+=f
            for r in roots:r["split"]=group
            all_roots+=roots
    fit_rows=[c for r in all_roots if r["split"]=="fit" for c in r["candidates"]]; fitted=fit_logistic(fit_rows)
    eval_roots=[r for r in all_roots if r["split"]=="evaluation"]
    eligible=[r for r in eval_roots if any(c["outcome"] in ("own_first","received_first") for c in r["candidates"])]
    choices={k:[] for k in ("model","prior","heuristic","oracle")}; selected={k:Counter() for k in choices}; detail=[]
    for r in eligible:
        cs=r["candidates"]; idx={"model":pick(cs,lambda c:model_score(c,fitted)),"prior":pick(cs,lambda c:c["logp"]),
            "heuristic":pick(cs,lambda c:c["heuristic"]),"oracle":pick(cs,lambda c:1 if c["outcome"]=="own_first" else 0)}
        row={"root_id":r["root_id"],"selected":{}}
        for k,j in idx.items():
            out=cs[j]["outcome"]; choices[k].append(int(out=="own_first")); selected[k][out]+=1; row["selected"][k]={"candidate":j,"outcome":out}
        detail.append(row)
    means={k:float(np.mean(v)) if v else None for k,v in choices.items()}; auc,brier=auc_brier([c for r in eval_roots for c in r["candidates"]],fitted)
    ci_prior=bootstrap(choices["model"],choices["prior"]) if eligible else [None,None]; ci_heur=bootstrap(choices["model"],choices["heuristic"]) if eligible else [None,None]
    coverage=len(eligible)/len(eval_roots) if eval_roots else 0; gate=(len(eligible)>=80 and coverage>=.2 and means["model"]>means["prior"] and means["model"]>means["heuristic"] and ci_prior[0]>0 and ci_heur[0]>0)
    counts=Counter(c["outcome"] for r in eval_roots for c in r["candidates"])
    result={"schema":"fox_e1_firsthit_result.v1","started_epoch":started,"finished_epoch":time.time(),"runtime":{"platform":platform.platform(),"python":platform.python_version(),"torch":torch.__version__,"threads":a.threads,"device":"cpu"},
      "hashes":{"prereg":sha256(a.prereg),"amendment":sha256(HERE/"protocol_amendment.json"),"timestamp_errata":sha256(HERE/"TIMESTAMP_ERRATA.md"),"code":sha256(Path(__file__)),"planner":sha256(SEARCH/"planner.py"),"checkpoint":sha256(a.checkpoint)},
      "fit":serial_fit(fitted),"collection":{"roots":Counter(r["split"] for r in all_roots),"evaluation_outcomes":counts,"eligible_evaluation_roots":len(eligible),"coverage":coverage,"identity_failures":failures},
      "metrics":{"selection_success":means,"model_minus_prior":means["model"]-means["prior"] if eligible else None,"model_minus_prior_ci95":ci_prior,"model_minus_heuristic":means["model"]-means["heuristic"] if eligible else None,"model_minus_heuristic_ci95":ci_heur,"candidate_auc":auc,"candidate_brier":brier,"selected_outcomes":selected},
      "gate":{"pass":gate,"dolphin":"GO" if gate else "NO-GO"},"selection_detail":detail,
      "limitations":["Primary branches hold both root actions after the three-frame candidate commitment; this is a fixed 90-frame intervention, not reactive policy continuation.","The fitted model is a tabular causal-root/action predictor without learned dynamics and is not attributable to historical E1 representation learning."]}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False,default=lambda x:dict(x))+"\n")
    print(json.dumps({"eligible":len(eligible),"coverage":coverage,"success":means,"gate":gate},sort_keys=True))

if __name__=="__main__":main()
