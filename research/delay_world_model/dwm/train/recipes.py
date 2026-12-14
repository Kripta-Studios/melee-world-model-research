"""Plain R3 configurations. Fail closed on ambiguous overrides or changed seals."""
import json
import math
import os
from pathlib import Path
from dwm.registry.records import file_sha,sha

VARIANTS=("inv","noinv","invperm","sig","rec","rnd128","inv64","rnd64","sup64","inv_k4")
SECTIONS={
    "encoder":"kind nc hist players items d depth act_emb train_embedding latent_dim projector projector_hidden train",
    "mask":"history controller_exclusion dead_max_action exclude_simultaneous queue",
    "sampling":"delays probabilities margin eval_seed eval_anchors eval_batch",
    "horizon":"state events inverse latent",
    "gradients":"both_inverse detach_reconstruction stop_gradient ema ema_tau",
    "heads":"predictor ar_depth ar_heads ar_width conditioning hidden bins symlog_limit change_weight events",
    "inverse":"enabled permuted analog_triggers",
    "regularizer":"kind variance covariance eps std_floor knots projections",
    "weights":"state events latent inverse regularizer reconstruction",
    "optimization":"optimizer lr weight_decay warmup clip batch updates checkpoints evaluation_count log_period",
    "pilot":"steps threshold common_steps target_gpu_hours seed minimum_free_mib train_seeds"
}
BASE="_origen schema alias source validation training_games validation_games device data_device precision cpu_threads reconstruct"
EXPECTED=set(BASE.split())|{s+"."+k for s,ks in SECTIONS.items() for k in ks.split()}


def plain(cfg):
    flat={}
    for k,v in cfg.items():
        if isinstance(v,dict):
            flat.update({k+"."+sub:x for sub,x in v.items()})
        else:
            flat[k]=v
    return flat


def unflatten(value):
    if not isinstance(value,dict) or set(value)!=EXPECTED:
        raise ValueError("unexpected configuration keys")
    cfg={}
    for k,x in value.items():
        values=x if isinstance(x,list) else [x]
        if (not values or any(type(v) not in (int,float,str,bool)
                              or (isinstance(v,float) and not math.isfinite(v)) for v in values)):
            raise ValueError("plain JSON required")
        section,sep,key=k.partition(".")
        if sep:
            cfg.setdefault(section,{})[key]=x
        else:
            cfg[k]=x
    return cfg


def unique(pairs):
    out=dict(pairs)
    if len(out)!=len(pairs):
        raise ValueError("duplicate configuration key")
    return out


def parse(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("unavailable configuration")
    return json.loads(path.read_bytes(),object_pairs_hook=unique)


def read(path):
    from dwm.train.encoder_data import check_config
    path=Path(path)
    c=unflatten(parse(path))
    check_config(c)
    name=c["alias"]
    if name not in VARIANTS or path.name!="enc_"+name+".json":
        raise ValueError("unregistered encoder")
    frozen=name.startswith("rnd")
    latent=not frozen and name!="sup64"
    inverse=latent and name!="noinv"
    if (type(c["_origen"]) is not str or not c["_origen"] or
            c["encoder"]["kind"]!="prereg16" or c["encoder"]["nc"]!=61 or
            c["encoder"]["latent_dim"]!=(64 if name.endswith("64") else 128) or
            c["encoder"]["train"] is not (not frozen) or
            c["reconstruct"] is not (name=="rec") or c["horizon"]["latent"]!=(4 if name=="inv_k4" else 1)
            or c["inverse"]["enabled"] is not inverse or c["inverse"]["permuted"] is not (name=="invperm")
            or c["gradients"]["stop_gradient"] is not False or c["gradients"]["ema"] is not False
            or c["regularizer"]["kind"]!=("none" if not latent else "sigreg" if name=="sig" else "vicreg")
            or c["pilot"]["train_seeds"]!=([0,1,2] if name in VARIANTS[:3] else [0])):
        raise ValueError("F1 treatment mismatch")
    expected=set() if frozen else {"state","events"}
    if latent:
        expected|={"latent","regularizer"}
    if inverse:
        expected.add("inverse")
    if name=="rec":
        expected.add("reconstruction")
    if ({k for k,v in c["weights"].items() if v>0}!=expected or
            any(type(v) not in (float,int) or v<0 for v in c["weights"].values())):
        raise ValueError("invalid active loss terms")
    opt=c["optimization"]
    if (not all(type(opt[k]) is int and opt[k]>0 for k in ("batch","evaluation_count","log_period"))
            or opt["checkpoints"]!=[0,500,1000,2000,4000] or c["pilot"]["steps"]!=200
            or opt["updates"]!=(0 if frozen else max(c["pilot"]["common_steps"]))
            or c["training_games"]!=512 or c["validation_games"]!=128 or not 0<opt["warmup"]<1
            or c["sampling"]["eval_seed"]!=20261212 or c["sampling"]["eval_anchors"]!=16):
        raise ValueError("wrong budget or sample")
    return c


def matrix(path):
    root=Path(os.environ["DWM"])
    records=parse(Path(path))
    if type(records) is not list or len(records)!=len(VARIANTS):
        raise ValueError("incomplete F1 matrix")
    result={}
    shared=None
    for entry in records:
        if set(entry)!={"alias","config","seeds"}:
            raise ValueError("matrix entry keys")
        name=entry["alias"]
        if (name not in VARIANTS or name in result or entry["config"]!="configs/enc_"+name+".json"
                or any(type(s) is not int for s in entry["seeds"])):
            raise ValueError("invalid variant, seeds or path")
        f=root/entry["config"]
        cfg=read(f)
        if cfg["alias"]!=name or entry["seeds"]!=cfg["pilot"]["train_seeds"]:
            raise ValueError("variant and training configuration disagree")
        key=sha({k:v for k,v in plain(cfg).items() if k not in {
            "alias","encoder.latent_dim","encoder.train","encoder.train_embedding","horizon.latent",
            "inverse.enabled","inverse.permuted","reconstruct","regularizer.kind","optimization.updates",
            "pilot.train_seeds"} and not k.startswith("weights.")})
        if shared is None:
            shared=key
        if key!=shared:
            raise ValueError("matrix changed a shared component")
        result[name]=dict(cfg=cfg,path=entry["config"],seeds=entry["seeds"],sha256=file_sha(f))
    counts=[sum(len(x["seeds"]) for x in result.values() if x["cfg"]["encoder"]["train"]==train)
            for train in (True,False)]
    if counts!=[14,2]:
        raise ValueError("R3 requires 14 trainings and two random controls")
    return result
