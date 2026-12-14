"""F1 training engine. The direct CLI is for the registered smoke run only."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
import platform
import random
import resource
import shutil
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch

from dwm.data import mirror, statistics
from dwm.data.leak import Catalog, compare_train_key
from dwm.eval.probes import read_stats, weight_digest
from dwm.models.encoders import EncoderObjective,count_modules
from dwm.registry import access
from dwm.registry.records import append,canonical,code_revision,file_sha,publication,sha,utc
from dwm.train import recipes
from dwm.train.encoder_data import Training,Validation


def initialize(cfg,seed):
    if type(seed) is not int or seed not in cfg["pilot"]["train_seeds"]:
        raise ValueError("unapproved training seed")
    torch.set_num_threads(cfg["cpu_threads"])
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    device=torch.device(cfg["device"])
    if device.type=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("registered CUDA training requires a local GPU")
        if cfg["precision"]=="bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("bfloat16 unavailable")
        torch.cuda.manual_seed_all(seed)
        if torch.cuda.mem_get_info()[0]<cfg["pilot"]["minimum_free_mib"]*(1<<20):
            raise MemoryError("insufficient free VRAM for this pilot")
        torch.cuda.reset_peak_memory_stats(device)
    return device


def training_environment(device):
    return dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                device=str(device),platform=platform.system(),cuda=str(torch.version.cuda),
                cudnn=torch.backends.cudnn.version(),deterministic=torch.are_deterministic_algorithms_enabled(),
                gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None)


def max_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024


def barrier(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def norms(terms,encoder):
    """Trunk norm of each weighted objective before clipping or the optimizer step."""
    params=[p for p in encoder.parameters() if p.requires_grad]
    values=[]
    for term in terms.values():
        gradients=torch.autograd.grad(term,params,retain_graph=True,allow_unused=False)
        values.append(torch.stack([x.detach().float().norm() for x in gradients]).norm())
    return torch.stack(values).detach()


class Engine:
    def __init__(self,cfg,normalization,seed):
        self.cfg,self.seed=cfg,seed
        self.device=initialize(cfg,seed)
        self.model=EncoderObjective(cfg,normalization,self.device).to(self.device)
        self.opt=cfg["optimization"]
        self.amp=self.device.type=="cuda" and cfg["precision"]=="bf16"
        self.parameters=[p for p in self.model.parameters() if p.requires_grad]
        self.step=0
        self.optimizer=(torch.optim.AdamW(self.parameters,lr=self.opt["lr"],
                        weight_decay=self.opt["weight_decay"]) if self.parameters else None)

    def advance(self,values,shift,*,profile=False):
        if self.model.frozen:
            rows,mask,stage=values
            with torch.no_grad(),torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.amp):
                code=self.model.encoder.encode_last(rows[:,:16],mask[:,:16],stage)
            return {"code_rms":code.float().square().mean().sqrt()},None
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        self.step+=1
        warmup=max(1,math.ceil(self.opt["warmup"]*self.opt["updates"]))
        rate=self.opt["lr"]*min(1.,self.step/warmup)
        for group in self.optimizer.param_groups:
            group["lr"]=rate
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.amp):
            total,terms,metrics=self.model(*values,shift=shift)
        scales=norms(terms,self.model.encoder) if profile else None
        total.backward()
        grad=torch.nn.utils.clip_grad_norm_(self.parameters,self.opt["clip"],error_if_nonfinite=True)
        self.optimizer.step()
        self.model.target.update(self.model.encoder)
        return dict(total=total.detach(),grad_norm=grad.detach(),
                    **{k:v.detach() for k,v in terms.items()},**metrics),scales

    @torch.no_grad()
    def evaluate(self,validation):
        self.model.eval()
        totals={}
        # No validation draw, including SIGReg, can alter subsequent training.
        devices=[torch.cuda.current_device()] if self.device.type=="cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.cfg["sampling"]["eval_seed"])
            for values in validation.iterate(self.device):
                n=len(values[0])
                with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.amp):
                    if self.model.frozen:
                        metrics,_=self.advance(values,0)
                    else:
                        loss,parts,info=self.model(*values,shift=int(self.cfg["inverse"]["permuted"]))
                        metrics=dict(total=loss,**parts,**info)
                for k,v in metrics.items():
                    totals[k]=totals.get(k,0)+v.float()*(1 if k=="simultaneous" else n)
        return scalar({k:v if k=="simultaneous" else v/validation.count for k,v in totals.items()})


def scalar(metrics):
    vals=torch.stack([x.float().detach() for x in metrics.values()]).cpu().tolist()
    if not all(map(math.isfinite,vals)):
        raise FloatingPointError("nonfinite training metric")
    return dict(zip(metrics,vals))


@contextmanager
def data(cfg,train_limit=None,val_limit=None):
    """One validated source mapping per run or sequential matrix. The val cache is bounded."""
    access.require("F1",phase="F1")
    catalog=Catalog()
    with mirror.load("rpar_train",limit=train_limit,catalog=catalog) as train:
        info=(statistics.fit(train) if train_limit is not None
              else read_stats("rpar_train",catalog.selection("rpar_train")))
        compare_train_key(info,train.games)
        with mirror.load("val_a",limit=val_limit or cfg["validation_games"],catalog=catalog) as val:
            validation=Validation(val,cfg)
            inputs=dict(train=dict(train.inputs),val=dict(val.inputs),val_anchors=validation.signature,
                        stats_sha256=sha(info),queue_regime="proxy offline")
        yield train,validation,info,inputs


def checkpoint(path,engine,info,inputs,signature,revision):
    enc=engine.model.encoder
    bundle=dict(schema="dwm-encoder/1",config=recipes.plain(engine.cfg),config_sha256=signature,
                seed=engine.seed,step=engine.step,code_rev=revision,latent_dim=enc.latent_dim,
                rep_dim=enc.rep_dim,train_index_sha=info["train_index_sha"],vocab=info["vocab"],
                stats=info["stats"],inputs=inputs,model=engine.model.state_dict(),
                encoder_sha256=weight_digest(enc))
    with path.open("xb") as dst:
        torch.save(bundle,dst)
        dst.flush()
        os.fsync(dst.fileno())
    return dict(file=path.name,sha256=file_sha(path),encoder_sha256=bundle["encoder_sha256"],
                step=engine.step,bytes=path.stat().st_size)


def safe_disk():
    for path in ("/mnt/c",os.environ["G"]):
        if shutil.disk_usage(path).free<20*(1<<30):
            raise OSError("insufficient disk headroom for F1")


def log_cost(mode,alias,seed,elapsed,device,success,where,steps):
    append(access.registry()/"compute_log.jsonl",
           dict(schema="dwm-compute/1",phase="F1",mode=mode,alias=alias,seed=seed,
                utc=utc(),seconds=round(elapsed,4),gpu_h=elapsed/3600 if device=="cuda" else 0.,
                farm_h=0,games=0,frames=0,updates=steps,success=success,output=str(where),runpod_usd=0))


def run(cfg,seed,folder,mode,bundle,*,source_hash,revision,budget_sha=None,argv=None):
    if mode not in ("pilot","smoke","matrix") or (mode=="matrix" and not budget_sha):
        raise ValueError("unsealed training attempt")
    safe_disk()
    train,validation,info,inputs=bundle
    if mode!="smoke" and (len(train.games)!=cfg["training_games"] or
                           validation.count!=cfg["validation_games"]*cfg["sampling"]["eval_anchors"]*2):
        raise ValueError("full development data required")
    compare_train_key(info,train.games)
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    config=recipes.plain(cfg)
    signature=sha(config)
    publication(folder/"config.json",canonical(config))
    publication(folder/"config.json.sha256",(signature+"\n").encode())
    began=utc()
    start=time.monotonic()
    success=False
    engine=None
    try:
        engine=Engine(cfg,info,seed)
        sampler=Training(train,cfg,seed)
        opt=cfg["optimization"]
        count=opt["updates"]
        if mode=="smoke":
            count=50
        elif mode=="pilot":
            count=cfg["pilot"]["steps"]
        steps=opt["checkpoints"]
        parameters=count_modules(engine.model)
        init=weight_digest(engine.model.encoder)
        files={}
        def save(tag):
            files[tag]=checkpoint(folder/(tag+".pt"),engine,info,inputs,signature,revision)
        if mode!="pilot":
            save("step_0")
        sample_norms=[]
        sample_keys=None
        profile_steps=min(cfg["pilot"]["steps"],count)
        validation_every=max(1,count//opt["evaluation_count"])
        pending=[]
        run_time=0.
        profile_time=0.
        profile_positions=0
        for i in range(1,count+1):
            t=time.perf_counter()
            values,shift=sampler.next(engine.device)
            metrics,grad=engine.advance(values,shift,profile=mode=="pilot")
            if grad is not None:
                sample_keys=[k for k in metrics if k in cfg["weights"]]
                sample_norms.append(grad)
            pending.append(torch.stack([v.detach().float() for v in metrics.values()]))
            log_now=(i%opt["log_period"]==0 or i in (1,count,profile_steps))
            val_now=(i%validation_every==0 or i==count)
            if log_now or val_now:
                barrier(engine.device)
            run_time+=time.perf_counter()-t
            if i==profile_steps:
                profile_time=run_time
                profile_positions=i*opt["batch"]
            if log_now or val_now:
                packed=torch.stack(pending)
                if not torch.isfinite(packed).all():
                    raise FloatingPointError("a training step produced a nonfinite metric")
                result=dict(utc=utc(),step=engine.step,iteration=i,
                            positions_s=i*opt["batch"]/run_time,
                            train=dict(zip(metrics,packed.mean(0).cpu().tolist())))
                pending.clear()
                if val_now:
                    result["val_a"]=engine.evaluate(validation)
                append(folder/"log.jsonl",result)
                if log_now:
                    print(cfg["alias"],seed,mode,i,count,round(result["positions_s"],1),"positions/s",flush=True)
            if mode!="pilot" and not engine.model.frozen and i in steps:
                save("step_"+str(i))
        if mode=="matrix" and engine.model.frozen:
            append(folder/"log.jsonl",dict(utc=utc(),step=0,iteration=0,val_a=engine.evaluate(validation)))
        if mode!="pilot":
            save("final")
            if engine.model.frozen and mode=="matrix":
                for i in steps[1:]:
                    save("step_"+str(i))
        final=weight_digest(engine.model.encoder)
        if engine.model.frozen and final!=init:
            raise ValueError("random reference was trained")
        grad_summary={}
        if sample_norms:
            gg=torch.stack(sample_norms).cpu().numpy()
            if len(gg)!=cfg["pilot"]["steps"] or not np.isfinite(gg).all():
                raise FloatingPointError("missing or nonfinite pilot gradients")
            grad_summary=dict(zip(sample_keys,np.median(gg,axis=0).tolist()))
            publication(folder/"gradient_norms.json",canonical(dict(terms=sample_keys,per_step=gg.tolist())))
        barrier(engine.device)
        elapsed=time.monotonic()-start
        device=engine.device
        record=dict(schema="dwm-encoder-run/1",mode=mode,alias=cfg["alias"],seed=seed,
                    code_rev=revision,started_utc=began,finished_utc=utc(),elapsed_s=elapsed,
                    argv=list(sys.argv if argv is None else argv),environment=training_environment(device),
                    inputs=inputs,train_index_sha=train.index_sha,source_sha256=source_hash,config_sha256=signature,
                    budget_sha256=budget_sha,first_draw=sampler.first_selection,control=engine.model.frozen,
                    initial_encoder_sha256=init,final_encoder_sha256=final,parameters=parameters,
                    updates=engine.step,iterations=count,positions=count*opt["batch"],profile_steps=profile_steps,
                    first_200_positions_s=profile_positions/profile_time if profile_time>0 else None,
                    profile_seconds=profile_time,peak_rss_bytes=max_rss(),
                    peak_vram_bytes=torch.cuda.max_memory_allocated() if device.type=="cuda" else 0,
                    reserved_vram_bytes=torch.cuda.max_memory_reserved() if device.type=="cuda" else 0,
                    gradient_medians=grad_summary,gpu_h=elapsed/3600 if device.type=="cuda" else 0.,
                    validation=dict(anchors=validation.count//2,observations=validation.count,
                                  delays=validation.hist),files=files,log_sha256=file_sha(folder/"log.jsonl"))
        publication(folder/"run.json",canonical(record))
        success=True
        return record
    finally:
        log_cost(mode,cfg["alias"],seed,time.monotonic()-start,cfg["device"],success,folder,
                 engine.step if engine is not None else 0)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True,type=Path)
    parser.add_argument("--seed",required=True,type=int)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--max-steps",required=True,type=int)
    parser.add_argument("--games-train",required=True,type=int)
    parser.add_argument("--games-val",required=True,type=int)
    args=parser.parse_args()
    cfg=recipes.read(args.config)
    if (args.seed,args.max_steps,args.games_train,args.games_val)!=(0,50,16,8):
        raise ValueError("comparative runs require a sealed matrix")
    if args.out.resolve()!=Path("/tmp/dwm_smoke_enc_"+cfg["alias"]) or args.out.is_symlink():
        raise ValueError("unregistered smoke destination")
    folder=args.out
    if folder.exists():
        folder=folder/("attempt_"+utc().replace(":",""))
    with data(cfg,args.games_train,args.games_val) as samples:
        result=run(cfg,args.seed,folder,"smoke",samples,source_hash=file_sha(args.config),revision=code_revision())
        print("smoke verified",result["alias"],result["iterations"],"updates",result["updates"],
              "RSS",result["peak_rss_bytes"],"VRAM",result["peak_vram_bytes"],flush=True)


if __name__=="__main__":
    main()
