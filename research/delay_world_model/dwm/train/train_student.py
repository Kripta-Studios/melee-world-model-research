"""R3 F4 training using Faynt's native teacher-forced cross entropy and joint KL."""
from __future__ import annotations
import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import resource
import shutil
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch
from torch.nn import functional as F

from dwm.contract import D_TRAIN
from dwm.data.faynt_inputs import Originals, to_tensors
from dwm.data.leak import Catalog
from dwm.eval.probes import read_stats
from dwm.models.students import Student, new_arena, load_student, verify_opponent, arena_path
from dwm.registry import access
from dwm.registry.records import append, canonical, code_revision, file_sha, publication, sha, utc
from dwm.train.pilot import sealed
from dwm.train.recipes import parse

VARIANTS = {"C0":"C0","CD2":"CD2","CD6":"CD6","CD12":"CD12","CM":"CM","CQpad":"CQ-pad",
            "CQfull":"CQ-full","CQfull_rec":"CQ-full-rec","P":"P"}


def configuration(path):
    cfg = parse(path)
    name = cfg["alias"]
    variant = VARIANTS[name]
    if Path(path).name!="student_"+name+".json" or cfg["variant"]!=variant:
        raise ValueError("configuration and alias differ")
    if any(type(x) not in (int,float,str,bool,list) for x in cfg.values()) or not cfg["_origen"]:
        raise ValueError("expected a flat student configuration")
    delays = ([0] if name=="C0" else [int(name[2:])] if name.startswith("CD") else list(D_TRAIN))
    queue = "full" if name.startswith("CQfull") else "pad" if name=="CQpad" else "none"
    expected = dict(schema="dwm-student-design/1",init="10M-Arena",training="train",validation="val_a",
                    mode="dagger" if name=="P" else "bc",delays=delays,own=1,queue=queue,
                    dcode=queue!="none" or name=="CM",rec=name.endswith("_rec"),
                    uncertainty=name=="P",film="opponent_only" if name=="P" else "none",
                    present_from="candidates_stopB" if name=="P" else "none",training_games=2199,
                    control_schema="ctrl15_raw_visible",history=16,queue_width=12,queue_hidden=64,
                    hidden=128,kl_to_init=.1,lr=2e-5,optimizer="AdamW",seed=0,device="cuda",
                    workers=1,teacher_temperature=1,teacher_buttons="shared_sample",pilot_steps=200,
                    eval_seed=20261212,precision="arena",sampling="per_sequence")
    if any(cfg.get(k)!=v for k,v in expected.items()):
        raise ValueError("unapproved student settings")
    if (cfg["positions"]%(cfg["batch"]*cfg["sequence"]*cfg["eval_periods"]) or
            cfg["sequence"]>256 or not (0<cfg["profile_safety_fraction"]<1)):
        raise ValueError("nonintegral or unsupported budget")
    return cfg


def categorical_kl(teacher,student):
    a = F.log_softmax(teacher.detach().float(),dim=-1)
    b = F.log_softmax(student.float(),dim=-1)
    return (a.exp()*(a-b)).sum(-1)


def conditional(head,hidden,previous,button):
    """Factor two is conditioned on a single, externally specified button category."""
    residual = head.to_residual(hidden)
    stick = head.components["main_stick"]
    residual = head.components["buttons"].update(residual,button)
    return stick.logits(residual,previous.main_stick)


def joint_kl(teacher,student,t_out,s_out,teacher_previous,student_previous,generator,valid):
    """KL(T||S). Only the stick conditional expectation is Monte Carlo."""
    t = t_out.logits["buttons"].detach().float()
    s = s_out.logits["buttons"]
    if s.shape!=t.shape or s.shape[:-1]!=valid.shape or valid.dtype!=torch.bool or not bool(valid.any()):
        raise ValueError("unaligned KL inputs")
    with torch.no_grad():
        probs = t.softmax(-1)
        buttons = torch.multinomial(probs.reshape(-1,probs.shape[-1]),1,
                                    generator=generator).reshape(valid.shape)
    # Arena may use bf16 hidden states with fp32 projection weights.
    dtype = teacher.policy.config.torch_compute_dtype
    with torch.autocast(device_type=t.device.type,dtype=dtype,enabled=dtype!=torch.float32):
        with torch.no_grad():
            tc = conditional(teacher.policy.controller_head,t_out.hidden_states,teacher_previous,buttons)
        sc = conditional(student.policy.controller_head,s_out.hidden_states,student_previous,buttons)
    value = categorical_kl(t,s) + categorical_kl(tc,sc)
    return value[valid].mean()


def supervised(student,reference,batch,generator,coefficient):
    """Anchor a policy to Arena on exactly the student's causal game, without the side adapter."""
    game,valid = batch["game"],batch["valid"]
    previous = game["p0"]["controller"]
    with torch.no_grad():
        t = reference(game_state_t=game,controller_t=previous,padding_mask=valid,return_dict=True)
        a = reference.codec.encode(previous)
        b = student.native.codec.encode(previous)
    s = student(game,batch["extra"],target=batch["target"],valid=valid)
    kl = joint_kl(reference,student.native,t,s,a,b,generator,valid)
    return s.loss+coefficient*kl,dict(nll=s.loss.detach(),kl_init=kl.detach())


class Batches:
    """One bounded game at a time. Delay RNG cannot affect the shared index stream."""
    def __init__(self,source,cfg,seed):
        self.src,self.cfg = source,cfg
        self.rng = np.random.default_rng(seed)
        self.delays = np.random.default_rng(np.random.SeedSequence([seed,1]))
        self.current = None
        self.turn = 0
        self.hashes = {}
        self.first = None
        self.order = np.arange(len(source.games))
        self.epoch = 0

    def next(self,device):
        cfg = self.cfg
        if self.turn%2==0:
            i = (self.turn//2)%len(self.order)
            if i==0:
                self.epoch+=1
                self.rng.shuffle(self.order)
            rec = self.src.games[self.order[i]]
            self.current = self.src.read(rec)
            prev = self.hashes.setdefault(rec["sha1"],self.current.source_sha)
            if prev!=self.current.source_sha:
                raise ValueError("source changed while sampling")
            self.key = rec["sha1"]
        game = self.current
        n,t = cfg["batch"],cfg["sequence"]
        start = self.rng.integers(135,game.n-120-13-t+1,size=(n,1))
        frames = start+np.arange(t)
        players = self.rng.integers(2,size=(n,1))
        d = self.delays.choice(cfg["delays"],size=(n,1))
        if self.first is None:
            self.first = sha([self.key,start.tolist(),players.tolist()])
        self.turn+=1
        return to_tensors(game.bc(frames,players,d,side=cfg["queue"]!="none"),device)


def validation_batches(source,cfg):
    """Reuse the same sampled positions at each evaluation. All draws are development-only."""
    if source.split!="val_a":
        raise ValueError("only development data for early stopping")
    rng = np.random.default_rng(cfg["eval_seed"])
    batch,steps = cfg["batch"],cfg["sequence"]
    for i,rec in enumerate(source.games[:cfg["validation_games"]]):
        game = source.read(rec)
        frames = rng.integers(135,game.n-120-13-steps+1,size=(batch,1))+np.arange(steps)
        ports = np.arange(batch)[:,None]%2
        delays = np.take(np.asarray(cfg["delays"]), (i*batch+np.arange(batch)[:,None])%len(cfg["delays"]))
        yield game.bc(frames,ports,delays,side=cfg["queue"]!="none")


@torch.no_grad()
def validate(student,validation,device):
    student.eval()
    total,count = 0.,0
    for sample in validation:
        b = to_tensors(sample,device)
        r = student(b["game"],b["extra"],target=b["target"],valid=b["valid"])
        n = int(b["valid"].sum())
        total+=r.loss.item()*n
        count+=n
    if not count or not math.isfinite(total):
        raise ValueError("invalid validation loss")
    return total/count


def initial(cfg,info,seed,device):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    mentor = new_arena(device).requires_grad_(False).eval()
    model = Student(new_arena(device),cfg["variant"],info,cfg["hidden"]).to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params,lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    gen = torch.Generator(device=device).manual_seed(seed)
    return model,mentor,params,optimizer,gen


def freeze_updates(cfg,pilot):
    if (pilot["updates"]!=200 or pilot["positions_s"]<=0 or
            pilot["peak_vram_bytes"]<=0 or pilot["peak_rss_bytes"]<=0):
        raise ValueError("invalid training profile")
    capacity = cfg["gpu_hours_cap"]*3600*cfg["profile_safety_fraction"]*pilot["positions_s"]
    per_step = cfg["batch"]*cfg["sequence"]
    k = cfg["eval_periods"]
    steps = math.floor(min(cfg["positions"],capacity)/(per_step*k))*k
    if steps<cfg["pilot_steps"]:
        raise ValueError("budget cannot support the comparison")
    return dict(steps=steps,positions=steps*per_step,batch=cfg["batch"],sequence=cfg["sequence"],
                gpu_cap_h=cfg["gpu_hours_cap"],target_h=steps*per_step/pilot["positions_s"]/3600,
                simulations=0,search_trials=1,training_games=cfg["training_games"])


def shared_keys(cfg):
    varying = {"_origen","variant","alias","queue","rec","dcode","delays"}
    return {k:v for k,v in cfg.items() if k not in varying}


def optimize(cfg,seed,steps,train,validation,info,folder,*,pilot=False):
    mode = "student_pilot" if pilot else "student_bc"
    device = torch.device(cfg["device"])
    if device.type!="cuda" or torch.cuda.mem_get_info()[0] < 4*1024**3:
        raise MemoryError("insufficient free VRAM for this pilot")
    if min(shutil.disk_usage(p).free for p in ("/mnt/c",os.environ["G"]))<20*1024**3:
        raise OSError("insufficient disk headroom")
    folder.mkdir(parents=True,exist_ok=False)
    sealed(folder/"student_config.json",cfg)
    revision = code_revision()
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    completed,ok = 0,False
    try:
        student,arena,params,opt,generator = initial(cfg,info,seed,device)
        stream = Batches(train,cfg,seed)
        # Re-read from the original split once per validation set, then retain
        # only the chosen windows. Validation does not advance either training RNG.
        val = [] if pilot else list(validation_batches(validation,cfg))
        best,history = None,[]
        pace,profile = 0.,None
        warmup = max(1,math.ceil(cfg["warmup"]*steps))
        student.train()
        for i in range(1,steps+1):
            t = time.monotonic()
            b = stream.next(device)
            if i==1:
                verify_opponent(student.native,b["game"],b["game"]["p0"]["controller"])
            for state in opt.param_groups:
                state["lr"] = cfg["lr"]*min(1.,i/warmup)
            opt.zero_grad(set_to_none=True)
            loss,meta = supervised(student,arena,b,generator,cfg["kl_to_init"])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params,cfg["clip"],error_if_nonfinite=True)
            opt.step()
            completed = i
            torch.cuda.synchronize()
            pace+=time.monotonic()-t
            rate = i*cfg["batch"]*cfg["sequence"]/pace
            if i==cfg["pilot_steps"]:
                profile = dict(updates=i,positions_s=rate,
                               peak_vram_bytes=torch.cuda.max_memory_allocated(),
                               peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
            if i==1 or i%cfg["log_period"]==0 or i==steps:
                report = dict(utc=utc(),step=i,positions_s=rate,loss=loss.item(),grad=norm.item(),
                              **{k:v.item() for k,v in meta.items()})
                append(folder/"student_log.jsonl",report)
                print(cfg["alias"],mode,i,round(rate,1),flush=True)
            if not pilot and i%(steps//cfg["eval_periods"])==0:
                value = validate(student,val,device)
                student.train()
                history.append(dict(step=i,nll=value))
                if best is None or value<best[0]:
                    best = (value,i,{k:v.detach().cpu().clone() for k,v in student.state_dict().items()})
            if time.monotonic()-started>cfg["gpu_hours_cap"]*3600:
                raise TimeoutError("student budget exceeded")
        if profile is None or revision!=code_revision():
            raise ValueError("profile missing or code changed")
        digest = None
        if not pilot:
            if len(history)!=cfg["eval_periods"] or best is None:
                raise ValueError("no provisional checkpoint")
            student.load_state_dict(best[-1],strict=True)
            student.eval()
            # Export to an exclusive subfolder, then publish the verified HF files
            # alongside the training metadata without truncating prior artifacts.
            checkpoint = folder/"export"
            digest = student.save(checkpoint)
            restored = load_student(checkpoint,device=device,expected=student.variant)
            with torch.no_grad():
                sample = to_tensors(val[0],device)
                x = student(sample["game"],sample["extra"]).logits
                y = restored(sample["game"],sample["extra"]).logits
                if x.keys()!=y.keys() or not all(torch.equal(x[k],y[k]) for k in x):
                    raise ValueError("policy changed in a save/load round trip")
            for f in checkpoint.iterdir():
                if f.is_symlink() or not f.is_file():
                    raise ValueError("unexpected policy file")
                publication(folder/f.name,f.read_bytes())
        payload = dict(schema="dwm-student-training/1",alias=cfg["alias"],code_rev=revision,
                       profile=profile,seed=seed,updates=completed,utc=utc(),mode=mode,
                       train_index_sha=train.index_sha,train_sources=stream.hashes,
                       queue_regime=cfg["queue_regime"],first_draw=stream.first,
                       validation_index_sha=validation.index_sha if not pilot else None,
                       epoch=stream.epoch,positions=steps*cfg["batch"]*cfg["sequence"],
                       params=student.parameters_by_module(),config_sha256=sha(cfg),
                       checkpoint_sha256=digest,validation=history,chosen_step=best[1] if best else None,
                       peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                       peak_vram_bytes=torch.cuda.max_memory_allocated(),
                       seconds=time.monotonic()-started,gpu_h=(time.monotonic()-started)/3600,
                       arena_sha256=file_sha(arena_path()/"model.safetensors"),
                       log_sha256=file_sha(folder/"student_log.jsonl"))
        if payload["gpu_h"]>cfg["gpu_hours_cap"]:
            raise TimeoutError("export outside the student budget")
        sealed(folder/"run.json",payload)
        ok = True
        return payload
    finally:
        elapsed = time.monotonic()-started
        append(access.registry()/"compute_log.jsonl",
               dict(schema="dwm-compute/1",phase="F4",mode=mode,alias=cfg["alias"],seed=seed,
                    utc=utc(),seconds=elapsed,gpu_h=elapsed/3600,farm_h=0,games=0,frames=0,
                    updates=completed,success=ok,output=str(folder),runpod_usd=0))


def prerequisites(alias):
    if alias=="P":
        raise ValueError("P consumes only the registered SIM DAgger training route")
    before = ("T-F4-01","T-F0-17")
    phase = "F4a"
    if alias in ("CD12","CQfull"):
        before+=("T-F4-02",)
    elif alias not in ("C0","CD2"):
        before+=("T-F4-02","T-F4-03","T-F3-03",)
        phase = "F4b"
    if any(not access.done(t) for t in before):
        raise ValueError("unfinished student prerequisites")
    access.check_phase(phase,check_contract=False)
    return phase


def execute(config,seed,out):
    cfg = configuration(config)
    name = cfg["alias"]
    phase = prerequisites(name)
    root = Path(os.environ["DWM_CKPT"])/"students"
    if (out!=root/(name+f"_s{seed}") or out.exists() or out.is_symlink()
            or seed!=cfg["seed"] or root.is_symlink()):
        raise ValueError("noncanonical or occupied destination")
    catalog = Catalog()
    train = Originals(cfg["training"],catalog,phase)
    val = Originals("val_a",catalog,phase)
    if len(train.games)!=cfg["training_games"] or len(val.games)!=163:
        raise ValueError("incorrect replay cohort")
    info = read_stats("train",train.games)
    budget = Path(os.environ["DWM_EXP"])/"F4"/"budget.json"
    if not budget.is_file():
        if name!="C0":
            raise ValueError("C0 pilot has not sealed the direct controls budget")
        record = optimize(cfg,seed,cfg["pilot_steps"],train,None,info,root/"pilot_C0",pilot=True)
        sealed(budget,dict(schema="dwm-bc-budget/1",profile=record["profile"],
                           run_sha256=file_sha(root/"pilot_C0/run.json"),
                           design=shared_keys(cfg),budget=freeze_updates(cfg,record["profile"])))
        gc.collect()
        torch.cuda.empty_cache()
    plan = json.loads(budget.read_bytes())
    if (sha(plan)!=file_sha(budget) or file_sha(budget)!=budget.with_suffix(".json.sha256").read_text().strip()
            or plan["design"]!=shared_keys(cfg) or plan["run_sha256"]!=file_sha(root/"pilot_C0/run.json")
            or freeze_updates(cfg,plan["profile"])!=plan["budget"]):
        raise ValueError("sealed student budget mismatch")
    result = optimize(cfg,seed,plan["budget"]["steps"],train,val,info,out)
    if name!="C0":
        control = json.loads((root/"C0_s0/run.json").read_bytes())
        for field in ("updates","positions","train_index_sha","train_sources","first_draw","arena_sha256"):
            if result[field]!=control[field]:
                raise ValueError("unpaired training field "+field)
    print("verified student",name,result["chosen_step"],result["checkpoint_sha256"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    execute(args.config,args.seed,args.out)


if __name__=="__main__":
    main()
