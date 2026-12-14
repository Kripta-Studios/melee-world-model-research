"""F1 readouts. Train and evaluation have separate, immutable anchor manifests."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import numpy as np
import torch

from dwm.data import mirror, leak, windows
from dwm.data.prepare import record
from dwm.eval import probe_heads as readouts
from dwm.registry import access
from dwm.registry.records import canonical, code_revision, file_sha, publication, sha

L0_SHA="20a9335437bd1e3f3e8de802cda888fbb0d4a6d74950dbf00dee16b82d116491"
L0_CONFIG="75a6168af8a4af19b7ada8aa5c00268538ec1870f02cff660a75a9f2852e4871"
RFOX_SHA="c544447b857440e85d8d1d138431ab80c406393dcaad6740f80074da813e1e03"
RPAR_SHA="6045e6fb9411f16ad13b9eadc502cd5dd3c7719b386ccc2fd81d3949b1abb3f5"


def design():
    path=Path(os.environ["DWM"])/"configs/probes_F1.json"
    from dwm.train.recipes import parse
    raw=parse(path)
    if not raw.pop("_origen",None) or any(isinstance(v,dict) for v in raw.values()):
        raise ValueError("plain R3 design and origin required")
    cfg={}
    for k,v in raw.items():
        section,sep,key=k.partition(".")
        if sep:
            cfg.setdefault(section,{})[key]=v
        else:
            cfg[k]=v
    if sha(cfg)!="bb12c34e6b6577cc0cc8a3a45a330acf34cb150cd3fb5f3082d598dec4c29bf4":
        raise ValueError("measurement protocol changed since T-F1-02")
    if (cfg["schema"]!="dwm-probes-design/1" or cfg["optimizer"]!="AdamW" or
            cfg["activation"]!="gelu" or cfg["standardize"]!="train_only" or
            cfg["perspectives"]!=[0,1] or cfg["roles"]!=["own","opponent"] or
            cfg["representations"]!=["h_pre","z_post"] or cfg["heads"]!=["linear","mlp"] or
            cfg["loss"]!={"continuous":"mse","categorical":"cross_entropy"} or
            cfg["bootstrap"]["confidence"]!=.95):
        raise ValueError("unrecognized measurement protocol")
    return cfg


def read_stats(split, games):
    access.require(split,phase="F1")
    if split not in ("train","rpar_train"):
        raise ValueError("training cohort required")
    name,digest=(("rfox_train_stats",RFOX_SHA) if split=="train" else ("rpar_train_stats",RPAR_SHA))
    path=access.registry()/"baselines"/(name+".json")
    if path.is_symlink() or file_sha(path)!=digest:
        raise ValueError("training statistics changed")
    result=json.loads(path.read_bytes())
    leak.compare_train_key(result,games)
    return result


def weight_digest(module):
    h=hashlib.sha256()
    for name,value in sorted(module.state_dict().items()):
        v=value.detach().cpu().contiguous().numpy()
        h.update(canonical([name,str(v.dtype),list(v.shape)]))
        h.update(v.tobytes())
    return h.hexdigest()


@dataclass
class Encoder:
    name:str
    module:torch.nn.Module
    control:str
    details:dict

    def freeze(self):
        self.module.eval().requires_grad_(False)
        self.details["encoder_sha256"]=weight_digest(self.module)
        return self

    def encode(self, x, stage):
        if self.module.training or any(p.requires_grad for p in self.module.parameters()):
            raise ValueError("a probe cannot train the encoder")
        if self.details["kind"]=="prereg":
            blocks=x[:,-self.module.k:,:,:33].contiguous()[:,None]
            h,z=self.module(blocks,stage)
            return h[:,0],z[:,0]
        return self.module.encode_endpoint(x,stage)


def l0_encoders(ckpt:Path,catalog,cfg):
    access.require("rpar_train",phase="F1")
    official=Path(os.environ["DWM_CKPT"])/"l0/w1l_actions_s1.pt"
    config_path=official.with_suffix(".config.json")
    if (ckpt.is_symlink() or ckpt.resolve()!=official.resolve() or file_sha(ckpt)!=L0_SHA
            or config_path.is_symlink() or file_sha(config_path)!=L0_CONFIG):
        raise ValueError("unverified L0 checkpoint or config")
    args=json.loads(config_path.read_bytes())
    expected={"enc_kind":"prereg","arm":"w1l","seed":1,"k":4,"hist":16,"d":128,"D":128}
    if (any(args.get(k)!=v for k,v in expected.items()) or
            args["train_games"]!=[g["sha1"] for g in catalog.selection("rpar_train")]):
        raise ValueError("L0 architecture or training split changed")
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ck=torch.load(ckpt,map_location="cpu",weights_only=True)
    if any(ck["config"].get(k)!=v for k,v in expected.items()):
        raise ValueError("L0 embedded architecture changed")
    weights={k.removeprefix("enc."):v for k,v in ck["model"].items() if k.startswith("enc.")}
    if not weights:
        raise ValueError("missing L0 encoder")
    md,dt=leak.e1_module("models"),leak.e1_module("data")
    voc=read_stats("train",catalog.selection("train"))["vocab"]
    vocab=dt.Vocab(voc)
    if not torch.equal(vocab.a_lut,weights["feat.lut"]):
        raise ValueError("L0 animation mapping differs")
    controls=[]
    for name,trained in (("l0_s1",True),("rnd_l0_s0",False)):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(cfg["seed"])
            feat=md.Feat(vocab.n_act,vocab.a_lut,weights["feat.mu"].clone(),
                         weights["feat.sd"].clone(),emb=args["act_emb"])
            net=md.BlockEncoder(feat,k=args["k"],d=args["d"],D=args["D"],
                                kind=args["enc_kind"],depth=args["enc_depth"])
        if trained:
            net.load_state_dict(weights,strict=True)
        meta=dict(kind="prereg",nc=33,k=4,train_games=512 if trained else 0,
                  seed=1 if trained else cfg["seed"],trained=trained,
                  checkpoint_sha256=L0_SHA if trained else None,
                  step=ck["step"] if trained else 0,config_sha256=L0_CONFIG,
                  normalization="original L0",vocab_sha256=sha(voc),
                  animation_lookup=[int(a) for a in voc["actions"]],classes=vocab.n_act)
        controls.append(Encoder(name,net,"rnd_l0_s0",meta).freeze())
    if controls[0].details["encoder_sha256"]==controls[1].details["encoder_sha256"]:
        raise ValueError("control was not reinitialized")
    return controls


def panel_size(split,games,cfg):
    access.require(split,phase="F1",record=False)
    if split in access.B_SPLITS:
        if not access._CLOSURE.get():
            raise access.AccessDenied("single STOP-B closure",split)
        raise ValueError("use the historical estimator inside the joint closure")
    sizes={"val_a":cfg["validation_games"],"rpar_val_a":cfg["subset_games"]}
    if split not in sizes or (games is not None and games!=sizes[split]):
        raise ValueError("wrong F1 development panel")
    return sizes[split]


def fixed_anchors(blk,cfg):
    seed=cfg["train_seed"] if blk.split=="rpar_train" else cfg["validation_seed"]
    a=windows.eval_anchors(blk,0,seed=seed,count=cfg["anchors_per_game"])
    if not np.array_equal(a[:,0],np.repeat(np.arange(len(blk.games)),cfg["anchors_per_game"])):
        raise ValueError("game order differs from frozen split")
    ids=[g["sha1"] for g in blk.games]
    doc=dict(split=blk.split,selection=blk.index_sha,seed=seed,stride=4,margin=120,
             ids=ids,frames=a[:,1].reshape(len(ids),-1).tolist(),perspectives=cfg["perspectives"])
    if blk.split=="rpar_val_a":
        access.require("val_a",phase="F1")
        path=access.registry()/"baselines/probe_anchors_val_a.json"
        if path.exists():
            full=json.loads(path.read_bytes())
            if any(full[k][:len(ids)]!=doc[k] for k in ("ids","frames")):
                raise ValueError("descriptive probe anchors diverged from V_a-128")
    record("probe_anchors_"+blk.split+".json",doc)
    return a,dict(split=blk.split,games=len(ids),game_sha1=ids,anchors=len(a),observations=len(a)*2,
                  seed=seed,inputs=blk.inputs,anchor_manifest_sha256=sha(doc))


def recovery_labels(x,stage,settings):
    """Observable recovery proxy. Matches the off_stage condition in sim.state."""
    e=leak.authority()
    if list(e.STAGES)!=settings["stages"] or stage is None:
        raise ValueError("unapproved platform lookup")
    idx=np.asarray(stage)
    if idx.shape!=(len(x),) or idx.dtype.kind not in "iu" or (idx<0).any() or (idx>=len(e.STAGES)).any():
        raise ValueError("invalid stage")
    edge=np.asarray(settings["edge"])[idx]
    off=(np.abs(x[:,e.CONT.index("pos_x")])>edge)|(x[:,e.CONT.index("pos_y")]<settings["below"])
    return (off & (x[:,e.I_AIR]!=0) & (x[:,e.I_STK]>0) &
            (x[:,e.I_ACT]>settings["dead_max_action"])).astype(np.int64)


def targets(rows,fields,vocab,cfg,stage=None):
    e=leak.authority()
    dt=leak.e1_module("data")
    v=dt.Vocab(vocab)
    truth,classes={},{}
    for slot,role in enumerate(cfg["roles"]):
        x=rows[:,slot]
        for field in fields:
            if field=="action":
                y=v.act(torch.from_numpy(x[:,e.I_ACT])).numpy()
                k=v.n_act
            elif field=="jumps_left":
                y,k=x[:,e.I_JMP].astype(np.int64),7
            elif field=="facing":
                y,k=x[:,e.I_FAC].astype(np.int64)+1,3
            elif field=="recovery":
                y,k=recovery_labels(x,stage,cfg["execution"]),2
            else:
                y,k=x[:,e.CONT.index(field)],0
            if (not np.isfinite(y).all()) or (k and not ((y>=0)&(y<k)).all()):
                raise ValueError("invalid physical label "+field)
            truth[field,role]=y.copy()
            classes[field]=k
    return truth,classes


@torch.no_grad()
def extract(blk,models,fields,vocab,cfg):
    anchors,meta=fixed_anchors(blk,cfg)
    access.require(blk.split,phase="F1")
    all_truth=[]
    buffers={(m.name,k):[] for m in models for k in cfg["representations"]}
    half=cfg["encoder_batch"]//2
    for start in range(0,len(anchors),half):
        g,f=anchors[start:start+half].T
        x=blk.gather(g,f[:,None]+np.arange(-15,1))
        rows=windows.perspective(np.repeat(x,2,axis=0),np.tile(np.arange(2),len(g)))
        all_truth.append(rows[:,-1,:,:33].copy())
        stage=torch.as_tensor(np.repeat(blk.stages[g],2),device=cfg["device"])
        source=torch.from_numpy(rows).to(cfg["device"])
        for enc in models:
            outputs=enc.encode(source,stage)
            if len(outputs)!=2:
                raise ValueError("expected pre- and post-projection representations")
            for key,rep in zip(cfg["representations"],outputs):
                if rep.ndim!=2 or len(rep)!=len(rows) or not torch.isfinite(rep).all():
                    raise ValueError("invalid representation")
                buffers[enc.name,key].append(rep.float().cpu())
    for enc in models:
        if weight_digest(enc.module)!=enc.details["encoder_sha256"]:
            raise ValueError("encoder mutated while collecting probes")
    truth,classes=targets(np.concatenate(all_truth),fields,vocab,cfg,np.repeat(blk.stages[anchors[:,0]],2))
    return dict(features={k:torch.cat(v) for k,v in buffers.items()},truth=truth,classes=classes,
                games=np.repeat(anchors[:,0],2),meta=meta)


def compute(train,valid,models,cfg):
    if (train["classes"]!=valid["classes"] or
            set(train["meta"]["game_sha1"]) & set(valid["meta"]["game_sha1"])):
        raise ValueError("probe split leakage or changing labels")
    weights=readouts.bootstrap_weights(valid["meta"]["games"],cfg["bootstrap"])
    table,groups={},{}
    for name,rep in train["features"]:
        for head in cfg["heads"]:
            for (field,role),scores,g,extra in readouts.evaluate_readouts(
                    train["features"][name,rep],valid["features"][name,rep],
                    train["truth"],valid["truth"],valid["games"],train["classes"],head,cfg,weights):
                key="/".join([name,rep,head,role,field])
                table[key]=dict(model=name,representation=rep,head=head,field=field,role=role,
                                scores=scores,train_other_count=extra,classes=train["classes"][field])
                groups[key]=g
            print("probed",name,rep,head,flush=True)
    for m in models:
        if m.name==m.control:
            continue
        for key,row in table.items():
            if row["model"]!=m.name:
                continue
            ctrl=m.control+"/"+key.split("/",1)[1]
            score="accuracy" if row["classes"] else "r2"
            row["random_minus_model"]={k:readouts.paired_difference(groups[ctrl],groups[key],weights,k)
                                       for k in (score,"skill")}
    return table,groups


def publish_once(path,data):
    if path.is_symlink():
        raise ValueError("probe output may not be a symlink")
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError("different results require a new version")
    else:
        publication(path,data)


def run(ckpt,split,games,fields,out):
    cfg=design()
    n=panel_size(split,games,cfg)
    if (not fields or len(set(fields))!=len(fields) or set(fields)-set(cfg["fields"])):
        raise ValueError("unrecognized probe fields")
    if out.resolve().parent!=(Path(os.environ["DWM_EXP"])/"F1").resolve() or out.suffix!=".json":
        raise ValueError("expected a registered F1 result")
    torch.set_num_threads(cfg["workers"])
    torch.use_deterministic_algorithms(True)
    c=leak.Catalog()
    stats=read_stats("rpar_train",c.selection("rpar_train"))
    models=l0_encoders(ckpt,c,cfg)
    for model in models:
        model.module.to(cfg["device"])
    vocab=stats["vocab"]
    with mirror.load("rpar_train",catalog=c) as panel:
        if len(panel.games)!=cfg["training_games"]:
            raise ValueError("incomplete probe fit cohort")
        train=extract(panel,models,fields,vocab,cfg)
        print("train",train["meta"]["anchors"],"anchors",flush=True)
    with mirror.load(split,limit=n,catalog=c) as panel:
        val=extract(panel,models,fields,vocab,cfg)
        print(split,val["meta"]["anchors"],"anchors",flush=True)
    table,groups=compute(train,val,models,cfg)
    aux=out.with_suffix(".by_game.npz")
    buf=io.BytesIO()
    np.savez_compressed(buf,**{key+"/"+stat:v for key,g in groups.items() for stat,v in g.items()})
    publish_once(aux,buf.getvalue())
    doc=dict(schema="dwm-probes/1",design=cfg,design_sha256=sha(cfg),fields=fields,
             code_rev=code_revision(),torch_version=str(torch.__version__),numpy_version=np.__version__,
             queue_regime=windows.QUEUE_REGIME, historical_replication=False,
             descriptive_subset=(split=="rpar_val_a"),train=train["meta"],validation=val["meta"],
             animation_lookup=vocab["actions"],label_vocab_sha256=sha(vocab),
             models={model.name:model.details for model in models},table=table,
             by_game=dict(file=aux.name,sha256=file_sha(aux),unit="game"))
    publish_once(out,canonical(doc))
    print("verified",out.name,file_sha(out),len(table),"rows",flush=True)
    for key,v in table.items():
        if v["field"]=="action" and v["role"]=="own" and v["head"]=="mlp":
            print(key,v["scores"]["accuracy"],flush=True)


def main():
    parser=argparse.ArgumentParser()
    selector=parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--ckpt",type=Path)
    selector.add_argument("--runs",type=Path)
    parser.add_argument("--split",required=True)
    parser.add_argument("--games",type=int)
    parser.add_argument("--fields")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.runs:
        if args.fields is not None:
            parser.error("matrix probes cover the complete field list")
        from dwm.eval.matrix_probes import run_matrix
        run_matrix(args.runs,args.split,args.games,args.out)
    else:
        run(args.ckpt,args.split,args.games,(args.fields or "action").split(","),args.out)


if __name__=="__main__":
    main()
