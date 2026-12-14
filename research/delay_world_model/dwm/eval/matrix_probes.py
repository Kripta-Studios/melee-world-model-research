"""T-F1-04. Paired representation probes, fixed panel and readouts for later diagnostics."""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import tempfile
import time
import numpy as np
import torch

from dwm.data import mirror, leak, windows
from dwm.eval import field_heads, field_scores, probes, probe_heads
from dwm.models.encoders import FrameEncoder
from dwm.registry import access
from dwm.registry.records import records, append, sha, file_sha, canonical, publication, code_revision, utc
from dwm.train import matrix_source, pilot, recipes


def protocol():
    design=probes.design()
    path=Path(os.environ["DWM"])/"configs/probe_matrix_F1.json"
    cfg=recipes.parse(path)
    if (cfg["schema"]!="dwm-f1-readout-execution/1" or not cfg["_origen"]
            or cfg["design_sha256"]!=sha(design) or cfg["selection"]!="none"
            or cfg["device"]!="cuda" or cfg["max_tasks_per_group"]!=32 or cfg["max_models_per_group"]!=4
            or cfg["measure_recovery"] is not True or cfg["seed_groups"]!=["inv","noinv","invperm"]
            or tuple(design["fields"])!=field_scores.FIELDS or cfg["dead_max_action"]!=10
            or cfg["stages"]!=[2,3,8,28,31,32] or cfg["below"]!=-6):
        raise ValueError("unexpected matrix probe protocol")
    from melee import stages
    from melee_llm.sim.state import SIM_STAGE
    lookup={v:k for k,v in SIM_STAGE.items()}
    if cfg["edge"]!=[stages.EDGE_GROUND_POSITION[lookup[n]] for n in cfg["stages"]]:
        raise ValueError("offstage coordinates differ from the installed simulator")
    return dict(design,device=cfg["device"],max_tasks_per_group=cfg["max_tasks_per_group"],execution=cfg)


def load_manifest(runs):
    from dwm.train.run_matrix import verify_run
    exp=Path(os.environ["DWM_EXP"])/"F1"
    if runs.is_symlink() or runs.resolve()!=(exp/"runs.json").resolve():
        raise ValueError("noncanonical run manifest")
    manifest=matrix_source.sealed(runs)
    matrix=Path(os.environ["DWM"])/"configs/matrix_F1.json"
    budget=pilot.read_budget(exp/"budget.json",matrix)
    entries=recipes.matrix(matrix)
    if (manifest["schema"]!="dwm-runs/1" or manifest["selection"] is not None
            or manifest["phase"]!="F1" or manifest["code_rev"]!=budget["code_rev"]
            or manifest["budget_sha256"]!=sha(budget) or manifest["matrix_sha256"]!=file_sha(matrix)
            or manifest["optimization_steps"]!=budget["frozen"]["common_steps"]
            or set(manifest["runs"])!=set(matrix_source.keys(entries))):
        raise ValueError("changed run manifest or budget")
    if (exp/"matrix_provider.json").exists() or "provider_sha256" in manifest:
        if manifest["provider_sha256"]!=sha(matrix_source.sealed(exp/"matrix_provider.json")):
            raise ValueError("provider evidence was modified")
    root=Path(os.environ["DWM_CKPT"])/"enc"
    if root.resolve()!=Path(os.environ["G"]).resolve()/"dwm-ckpt/enc":
        raise ValueError("foreign checkpoint tree")
    for key in matrix_source.keys(entries):
        name,s=key.rsplit("_s",1)
        seed=int(s)
        entry=manifest["runs"][key]
        item=pilot.existing(root/key,manifest["code_rev"],entries[name]["sha256"],"matrix",sha(budget))
        if item is None or item[0]!=root/key:
            raise ValueError("unapproved training run")
        cfg=recipes.unflatten(budget["frozen"]["effective_configs"][name])
        if verify_run(item[0],item[1],cfg,name,seed,manifest["inputs"])!=entry:
            raise ValueError("manifest run or snapshot changed")
    return manifest


def encoder(key,entry,info,inputs,revision,snapshot="final"):
    row=entry["snapshots"][snapshot]
    folder=Path(entry["directory"])
    path=folder/(snapshot+".pt")
    if (row["file"]!=path.name or path.is_symlink() or file_sha(path)!=row["sha256"]
            or folder!=(Path(os.environ["DWM_CKPT"])/"enc"/key)):
        raise ValueError("unverified probe checkpoint")
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    if (checkpoint["code_rev"]!=revision or checkpoint["schema"]!="dwm-encoder/1"
            or checkpoint["step"]!=row["step"] or checkpoint["inputs"]!=inputs
            or checkpoint["seed"]!=entry["seed"] or checkpoint["encoder_sha256"]!=row["encoder_sha256"]
            or checkpoint["config_sha256"]!=sha(checkpoint["config"])
            or checkpoint["config_sha256"]!=entry["config_sha256"]
            or checkpoint["vocab"]!=info["vocab"] or checkpoint["stats"]!=info["stats"]
            or checkpoint["train_index_sha"]!=info["train_index_sha"]):
        raise ValueError("disagreement between training and probe configuration")
    cfg=recipes.unflatten(checkpoint["config"])
    vocab=leak.e1_module("data").Vocab(info["vocab"])
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        model=FrameEncoder(cfg,vocab,info["stats"])
    selected={k.removeprefix("encoder."):v for k,v in checkpoint["model"].items() if k.startswith("encoder.")}
    model.load_state_dict(selected,strict=True)
    if (probes.weight_digest(model)!=row["encoder_sha256"] or checkpoint["latent_dim"]!=model.latent_dim
            or entry["control"]==cfg["encoder"]["train"] or cfg["alias"]!=entry["alias"]):
        raise ValueError("encoder identity or activation mismatch")
    control="rnd"+str(model.latent_dim)+"_s0"
    details=dict(kind="frame",nc=61,seed=entry["seed"],trained=not entry["control"],
                 checkpoint_sha256=row["sha256"],config_sha256=entry["config_sha256"],
                 step=row["step"],snapshot=snapshot,train_games=512 if not entry["control"] else 0,
                 normalization="R-PAR train",latent_dim=model.latent_dim,
                 vocab_sha256=sha(info["vocab"]),control=control)
    return probes.Encoder(key,model,control,details).freeze()


def extract_pair(catalog,models,cfg,info):
    fields=list(field_scores.FIELDS+field_scores.EXTRA_FIELDS)
    for model in models:
        model.module.to(cfg["device"])
    with mirror.load("rpar_train",catalog=catalog) as panel:
        leak.compare_train_key(info,panel.games)
        train=probes.extract(panel,models,fields,info["vocab"],cfg)
    with mirror.load("val_a",catalog=catalog,limit=cfg["validation_games"]) as panel:
        val=probes.extract(panel,models,fields,info["vocab"],cfg)
    if (train["classes"]!=val["classes"] or set(train["meta"]["game_sha1"])&set(val["meta"]["game_sha1"])
            or train["meta"]["observations"]!=16384 or val["meta"]["observations"]!=4096):
        raise ValueError("incorrect probe cohorts")
    for model in models:
        model.module.to("cpu")
    return train,val


def array_identity(panel):
    """Bind the fit to actual feature and target values, dtype, order and shape."""
    digest=hashlib.sha256()
    for kind in ("features","truth"):
        for key,value in sorted(panel[kind].items()):
            x=np.ascontiguousarray(value.detach().cpu().numpy() if torch.is_tensor(value) else value)
            if x.dtype.hasobject or not np.isfinite(x).all():
                raise ValueError("invalid numeric probe panel")
            digest.update(canonical([kind,key,x.dtype.str,x.shape,x.nbytes]))
            digest.update(memoryview(x).cast("B"))
    digest.update(canonical(panel["classes"]))
    return digest.hexdigest()


def save_state(path,state):
    if path.exists() or path.is_symlink() or path.resolve()!=path:
        raise ValueError("conflicting fitted probe state")
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        torch.save(state,tmp)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name,path)
    return file_sha(path)


def finish_state(path,state,ctx,key,seconds):
    """An interrupted block must reproduce the full model bytes before resealing."""
    meta=path.with_suffix(".json")
    side=meta.with_suffix(".json.sha256")
    if path.resolve()!=path or any(x.is_symlink() for x in (path,meta,side)) or side.exists():
        raise ValueError("unexpected readout location or existing seal")
    if path.exists():
        buf=io.BytesIO()
        torch.save(state,buf)
        digest=hashlib.sha256(buf.getbuffer()).hexdigest()
        if digest!=file_sha(path):
            raise ValueError("incomplete readout differs from deterministic refit")
    elif meta.exists():
        raise ValueError("incomplete state receipt without weights")
    else:
        digest=save_state(path,state)
    if meta.exists():
        seconds=recipes.parse(meta)["seconds"]
    if type(seconds) not in (float,int) or not np.isfinite(seconds) or seconds<0:
        raise ValueError("invalid probe elapsed time")
    receipt=dict(path=str(path),sha256=digest,context=ctx,key=list(key),seconds=seconds)
    pilot.sealed(meta,receipt)


def readouts(train,valid,keys,head,ctx,cfg):
    """Fit a fixed block of same-width feature matrices, never evaluate on the fit set."""
    from dwm.eval.batched_probes import fit_many
    base=Path(os.environ["DWM_CKPT"])/"probes"/sha(ctx)
    if base.resolve()!=Path(os.environ["G"]).resolve()/"dwm-ckpt/probes"/sha(ctx):
        raise ValueError("foreign readout directory")
    paths={k:base/("_".join([*k,head])+".pt") for k in keys}
    missing=[k for k in keys if not paths[k].with_suffix(".json.sha256").exists()]
    if missing:
        start=time.monotonic()
        fitted=fit_many({k:train["features"][k] for k in keys},train["truth"],train["classes"],head,cfg)
        torch.cuda.synchronize()
        elapsed=time.monotonic()-start
        for key in missing:
            path=paths[key]
            finish_state(path,fitted[key],ctx,(*key,head),elapsed/len(keys))
        append(access.registry()/"compute_log.jsonl",dict(schema="dwm-compute/1",phase="F1",
               mode="readout",utc=utc(),block=[list(k) for k in keys],head=head,seed=cfg["seed"],
               seconds=elapsed,gpu_h=elapsed/3600,farm_h=0,games=0,frames=0,runpod_usd=0,
               updates=cfg["steps"],success=True,output=str(base),context_sha256=sha(ctx)))
        del fitted
    for key in keys:
        path=paths[key]
        rec=matrix_source.sealed(path.with_suffix(".json"))
        if (rec["path"]!=str(path) or path.is_symlink() or file_sha(path)!=rec["sha256"]
                or rec["context"]!=ctx or rec["key"]!=[*key,head]):
            raise ValueError("different saved readout")
        state=torch.load(path,map_location="cpu",weights_only=True)
        yield key,field_heads.predict(state,valid["features"][key],cfg["device"]),rec


def blocks(features,limit):
    sizes={}
    for key,x in features.items():
        sizes.setdefault(tuple(x.shape),[]).append(key)
    for group in sizes.values():
        for i in range(0,len(group),limit):
            yield group[i:i+limit]


def collect(train,valid,cfg,ctx):
    measurements={}
    heads={}
    perspective=np.arange(len(valid["games"]))%2
    for keys in blocks(train["features"],cfg["execution"]["max_models_per_group"]):
        for head in cfg["heads"]:
            for (name,rep),pred,receipt in readouts(train,valid,keys,head,ctx,cfg):
                head_key="/".join([name,rep,head])
                heads[head_key]=receipt
                if set(pred)!=set(train["truth"]):
                    raise ValueError("missing field or player")
                for (field,role),p in pred.items():
                    key=head_key+"/"+role+"/"+field
                    measurements[key]=field_scores.grouped(
                        train["truth"][field,role],valid["truth"][field,role],p,
                        valid["games"],train["classes"][field],field=="action",perspective=perspective)
            print("probed",head,keys,"total",len(measurements),flush=True)
    return measurements,heads


def summarize(models,groups,classes,cfg,weights):
    """All scalar scores, all prescribed seeds, and paired fixed contrasts."""
    controls={m.name:m.control for m in models}
    means,contrasts,table={},{},{}
    for key,stats in groups.items():
        name,rep,head,role,field=key.split("/")
        if not (stats["n"].shape==(len(weights[0]),2) and
                np.all(stats["n"]==cfg["anchors_per_game"])):
            raise ValueError("incomplete paired perspective")
        table[key]=dict(model=name,representation=rep,head=head,role=role,field=field,classes=classes[field])
        if name!=controls[name]:
            ctrl=controls[name]+"/"+key.split("/",1)[1]
            contrasts["gap/"+key]=(ctrl,key)
        if name=="inv_s0":
            suffix="/"+key.split("/",1)[1]
            for arm in cfg["execution"]["seed_groups"]:
                means[arm+"_avg"+suffix]=[f"{arm}_s{s}"+suffix for s in (0,1,2)]
            for ctrl in ("noinv","invperm"):
                for s in ("s0","s1","s2","avg"):
                    contrasts[f"inv_minus_{ctrl}/{s}"+suffix]=(
                        f"inv_{s}"+suffix,f"{ctrl}_{s}"+suffix)
            contrasts["inv_minus_inv_k4/s0"+suffix]=(key,"inv_k4_s0"+suffix)
    scores=field_scores.summarize_many(groups,weights,means=means,contrasts=contrasts,
                                      block_size=cfg["execution"]["bootstrap_block"])
    for key,row in table.items():
        row["scores"]=scores[key]
        if "gap/"+key in scores:
            row["random_minus_model"]=scores["gap/"+key]
    return (table,{k:scores[k] for k in means},
            {k:scores[k] for k in contrasts if not k.startswith("gap/")})


def run_matrix(runs,split,games,out):
    access.require(split,phase="F1",record=False)
    exp=Path(os.environ["DWM_EXP"])/"F1"
    if (split!="val_a" or games!=128 or out.resolve()!=(exp/"probes.json").resolve() or
            out.is_symlink() or not all(access.done(t) for t in ("T-F1-02","T-F1-03"))):
        raise ValueError("unapproved probe evaluation")
    cfg=protocol()
    rev=code_revision()
    manifest=load_manifest(runs)
    torch.set_num_threads(cfg["workers"])
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise ValueError("approved readout backend unavailable")
    catalog=leak.Catalog()
    stats=probes.read_stats("rpar_train",catalog.selection("rpar_train"))
    models=probes.l0_encoders(Path(os.environ["DWM_CKPT"])/"l0/w1l_actions_s1.pt",catalog,cfg)
    models.extend(encoder(key,entry,stats,manifest["inputs"],manifest["code_rev"])
                  for key,entry in sorted(manifest["runs"].items()))
    train,val=extract_pair(catalog,models,cfg,stats)
    reference=recipes.parse(exp/"probes_l0.json")
    for key,panel in (("train",train),("validation",val)):
        if reference[key]!=panel["meta"] or reference["design_sha256"]!=cfg["execution"]["design_sha256"]:
            raise ValueError("probe panel or configuration changed since L0")
    context=dict(schema="dwm-readout-binding/1",manifest_sha256=sha(manifest),config_sha256=sha(cfg),
                 torch=str(torch.__version__),numpy=np.__version__,backend=torch.cuda.get_device_name(),
                 array_sha256={"train":array_identity(train),"validation":array_identity(val)},
                 train=train["meta"]["anchor_manifest_sha256"],val=val["meta"]["anchor_manifest_sha256"],
                 model_sha256={m.name:m.details["encoder_sha256"] for m in models},
                 routines={k:file_sha(Path(__file__).with_name(k+".py")) for k in
                           ("matrix_probes","field_heads","batched_probes","field_scores","probe_heads","probes")})
    print("verified inputs",sha(context),len(models),train["meta"]["observations"],val["meta"]["observations"],flush=True)
    groups,heads=collect(train,val,cfg,context)
    weights=probe_heads.bootstrap_weights(val["meta"]["games"],cfg["bootstrap"])
    table,averages,comparisons=summarize(models,groups,train["classes"],cfg,weights)
    if (len(table)!=18*2*2*2*15 or len(heads)!=72 or len(averages)!=360 or len(comparisons)!=1080
            or rev!=code_revision() or file_sha(runs)!=sha(manifest)):
        raise ValueError("incomplete probes or changed inputs")
    path=out.with_suffix(".by_game.npz")
    buf=io.BytesIO()
    np.savez_compressed(buf,**{k+"/"+f:v for k,row in groups.items() for f,v in row.items()})
    probes.publish_once(path,buf.getvalue())
    heads_path=out.with_suffix(".readouts.json")
    pilot.sealed(heads_path,dict(context=context,heads=heads))
    out_doc=dict(schema="dwm-matrix-probes/1",phase="F1",code_rev=rev,runs_sha256=sha(manifest),
        design=cfg,design_sha256=sha(cfg),classes=train["classes"],fields=list(field_scores.FIELDS),
        auxiliary=list(field_scores.EXTRA_FIELDS),families=field_scores.FAMILIES,
        train=train["meta"],validation=val["meta"],models={m.name:m.details for m in models},
        controls={m.name:m.control for m in models},table=table,seed_means=averages,contrasts=comparisons,
        label_vocab_sha256=sha(stats["vocab"]),animation_lookup=stats["vocab"]["actions"],
        by_game=dict(file=path.name,sha256=file_sha(path),unit="game",axes=["game","perspective"]),
        readouts=dict(file=heads_path.name,sha256=file_sha(heads_path)),queue_regime=windows.QUEUE_REGIME,
        selection=None,estimate="game percentile paired",replicates=10000)
    print("verified",out.name,pilot.sealed(out,out_doc),len(table),"fields and roles",flush=True)
