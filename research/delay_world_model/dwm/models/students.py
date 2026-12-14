"""Train only the last native block, controller head and the requested adapters.

The native HF implementation keeps ownership of its cache and autoregressive
controller. Short scoped hooks add the residuals on the native computation path.
"""
from __future__ import annotations
from contextlib import contextmanager, ExitStack
import importlib
import json
import math
import os
from pathlib import Path
import shutil

import torch
from torch import nn
from torch.nn import functional as F

from dwm.models.structured import (ModelBatch,StructuredInput,FIELDS,normalize_controls,
                                    CONTROL_SCHEMA)
from dwm.registry.records import canonical,publication,file_sha,sha

VARIANTS = ("C0","CD2","CD6","CD12","CM","CQ-pad","CQ-full","CQ-full-rec","P")
SOURCE_FILES = ("modeling_faynt.py","faynt_native.py","configuration_faynt.py",
                "controller_codec.py","tensor_batch.py")


def arena_path():
    return Path(os.environ["MD"])/"vendor/Faynt-Tournament/weights/Faynt-10M-Arena"


def new_arena(device="cpu",path=None):
    """Call under the local weights gate. Never download a model or code."""
    from transformers import AutoModel
    directory = Path(path) if path is not None else arena_path()
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    for name in SOURCE_FILES:
        p = directory/name
        if p.is_symlink() or file_sha(p)!=file_sha(arena_path()/name):
            raise ValueError("foreign policy source")
    model = AutoModel.from_pretrained(str(directory),trust_remote_code=True,
                                      local_files_only=True).eval()
    if tuple(model.codec.component_order)!=("buttons","main_stick"):
        raise ValueError("the policy head must use the custom_v1 factorization")
    return model.to(device)


def zero_head(n,m,width):
    layer = nn.Sequential(nn.Linear(n,width),nn.GELU(),nn.Linear(width,m))
    nn.init.zeros_(layer[-1].weight)
    nn.init.zeros_(layer[-1].bias)
    return layer


def fourier(d):
    t = d.float()/18.
    return torch.stack([t,torch.sin(t*math.pi),torch.cos(t*math.pi)],-1)


def opponent_slice(encoder):
    """Indices in SlippiEncoder's actual encoded frame, before input projection."""
    c = encoder.config
    def basis(learned,n):
        return c.encoder_hidden_size + (n if c.hybrid_embed else 0) if learned else n
    core = (14 + basis(c.use_learned_action,encoder.ACTION_SIZE) +
            basis(c.use_learned_character,encoder.CHARACTER_SIZE))
    first = core+(core+1 if c.use_self_nana else 0)
    end = first+2*core+1
    if end+encoder.STAGE_SIZE>encoder.output_dim or encoder._calculate_output_dim()!=encoder.output_dim:
        raise ValueError("unsupported player encoding")
    return slice(first,end)


def verify_opponent(model,game,controller):
    """Prove that the selected interval equals the encoder's full p1 segment."""
    enc = model.policy.encoder
    labels = model.codec.encode(controller)
    encoded = enc(game,labels)
    p0 = enc._player_from_game(game,True)
    p1 = enc._player_from_game(game,False)
    prefix,device = labels.buttons.shape,labels.buttons.device
    x = enc._embed_player(p0,prefix,device,with_nana=enc.config.use_self_nana)
    y = enc._embed_player(p1,prefix,device,with_nana=True)
    sl = opponent_slice(enc)
    if not (x.shape[-1]==sl.start and y.shape[-1]==sl.stop-sl.start and
            torch.equal(encoded[...,:sl.start],x.float()) and torch.equal(encoded[...,sl],y.float())):
        raise ValueError("opponent token mismatch")
    return sl


def add_aligned(out,offset):
    value = offset
    if out.ndim==3 and offset.ndim==2 and out.shape[1]==1:
        value = offset[:,None]
    if out.shape!=value.shape:
        raise ValueError("adapter is misaligned with the state token")
    return out+value.to(dtype=out.dtype)


class QueueGRU(nn.Module):
    """The state is unchanged for invalid slots, including an empty D=0 queue."""
    def __init__(self,width=64):
        super().__init__()
        self.cell = nn.GRUCell(15,width)
        self.width = width

    def forward(self,controls,mask):
        shape = mask.shape[:-1]
        x = controls.reshape(math.prod(shape),mask.shape[-1],15)
        valid = mask.reshape(math.prod(shape),mask.shape[-1])
        h = x.new_zeros((len(x),self.width))
        for t in range(x.shape[1]):
            h = torch.where(valid[:,t,None],self.cell(x[:,t],h),h)
        return h.reshape(*shape,self.width)


class SideNetwork(nn.Module):
    fields = FIELDS

    def __init__(self,info,dim,width,recurrent):
        super().__init__()
        self.inputs = StructuredInput(info,width)
        self.queue = QueueGRU()
        size = self.inputs.state.rep_dim+64
        self.recurrent = nn.GRUCell(size,width) if recurrent else None
        self.project = zero_head(width if recurrent else size,dim,width)

    def forward(self,batch,reset=None,previous=None):
        data = self.inputs(batch)
        x = torch.cat([data.representation,self.queue(data.controls,data.mask)],dim=-1)
        if self.recurrent is None:
            if previous is not None:
                raise ValueError("nonrecurrent side network received memory")
            return self.project(x),None
        z = x[:,None] if x.ndim==2 else x
        if reset is None:
            reset = torch.zeros(z.shape[:2],dtype=torch.bool,device=x.device)
        if reset.ndim==1:
            reset = reset[:,None]
        if reset.shape!=z.shape[:2]:
            raise ValueError("unaligned side-network resets")
        h = previous
        if h is None:
            h = z.new_zeros((len(z),self.recurrent.hidden_size))
        outputs = []
        for i in range(z.size(1)):
            h = self.recurrent(z[:,i],torch.where(reset[:,i,None],0.,h))
            outputs.append(h)
        result = torch.stack(outputs,dim=1)
        return self.project(result[:,0] if x.ndim==2 else result),h


class Adapters(nn.Module):
    def __init__(self,native,variant,info=None,width=128):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError("unregistered student")
        self.variant = variant
        self.width = width
        dim = native.policy.config.d_model
        if variant=="CM" or variant.startswith("CQ-"):
            self.delay = zero_head(3,dim,64)
        if variant=="CQ-pad":
            self.queue = QueueGRU()
            self.pad_proj = nn.Linear(64,dim)
            nn.init.zeros_(self.pad_proj.weight)
            nn.init.zeros_(self.pad_proj.bias)
        if variant.startswith("CQ-full"):
            self.side = SideNetwork(info,dim,width,variant.endswith("-rec"))
        if variant=="P":
            self.opponent = opponent_slice(native.policy.encoder)
            self.film = zero_head(6,2*(self.opponent.stop-self.opponent.start),64)

    @property
    def fields(self):
        if hasattr(self,"side"):
            return FIELDS
        if hasattr(self,"queue"):
            return ("D","own_queue","queue_mask")
        if hasattr(self,"film"):
            return ("D","anim_entropy","p_event")
        return ("D",) if hasattr(self,"delay") else ()

    def effects(self,extra,reset,previous):
        if set(extra)!=set(self.fields):
            raise ValueError("mismatch between policy mode and supplied causal fields")
        out = {}
        h = None
        if hasattr(self,"delay"):
            out["delay"] = self.delay(fourier(extra["D"]))
        if hasattr(self,"side"):
            batch = ModelBatch.from_inputs(extra)
            out["side"],h = self.side(batch,reset,previous)
        if hasattr(self,"queue"):
            mask = extra["queue_mask"]
            u = normalize_controls(extra["own_queue"],mask,extra["D"],schema=CONTROL_SCHEMA)
            out["pad"] = self.pad_proj(self.queue(u,mask))
        if hasattr(self,"film"):
            d,e,p = (extra[k] for k in ("D","anim_entropy","p_event"))
            if e.shape!=(*d.shape,2) or p.shape!=(*d.shape,2,4):
                raise ValueError("expected two players and all four event probabilities")
            # In mixed batches the identity branch cannot read a sentinel NaN.
            active = d>0
            if bool(active.any()):
                x = torch.cat((e[...,1:2],p[...,1,:],d.float().unsqueeze(-1)/18.),-1)
                x = torch.where(active[...,None],x,0.)
                if not bool(torch.isfinite(x).all()):
                    raise ValueError("invalid uncertainty")
                out["film"] = torch.where(active[...,None],self.film(x),0.)
        return out,h

    def apply_film(self,encoded,params):
        sl = self.opponent
        gain,bias = params.chunk(2,-1)
        other = encoded[...,sl]
        if other.shape!=gain.shape:
            raise ValueError("incorrect opponent interval")
        modified = other*(1.+gain.to(other.dtype))+bias.to(other.dtype)
        return torch.cat((encoded[...,:sl.start],modified,encoded[...,sl.stop:]),-1)


def filter_inputs(adapters,payload):
    # Reject provenance and labels before entry into any learned path.
    if not set(payload).issubset(set(FIELDS)|{"anim_entropy","p_event"}):
        raise ValueError("forbidden extra inputs")
    return {k:payload[k] for k in adapters.fields}


class Student(nn.Module):
    def __init__(self,native,variant,info=None,width=128):
        super().__init__()
        self.native = native
        self.variant = variant
        self.info = info if variant.startswith("CQ-full") else None
        native.requires_grad_(False)
        native.policy.backbone.layers[-1].requires_grad_(True)
        native.policy.controller_head.requires_grad_(True)
        self.extra = Adapters(native,variant,info,width).to(next(native.parameters()).device)
        self._active = False

    def train(self,mode=True):
        # The policy uses eval-mode inference math in both paths. Eval mode does
        # not disable autograd. This also prevents checkpoint recomputation after
        # the scoped hooks have been removed.
        super().train(mode)
        self.native.eval()
        return self

    @contextmanager
    def adapted(self,payload,reset=None,*,previous=None,enabled=True):
        if self._active:
            raise RuntimeError("concurrent forwards on one cached policy")
        if not enabled:
            yield None
            return
        aux = filter_inputs(self.extra,payload)
        effects,h = self.extra.effects(aux,reset,previous)
        policy = self.native.policy
        trunk = policy.backbone
        if self.native.training and getattr(policy.config,"gradient_checkpointing",False):
            raise ValueError("use Student.train(), not native.train()")
        self._active = True
        counts = {}
        def hook(name):
            def apply(module,args,result):
                counts[name] = counts.get(name,0)+1
                if name=="film":
                    return self.extra.apply_film(result,effects[name])
                return add_aligned(result,effects[name])
            return apply
        try:
            with ExitStack() as stack:
                for name,target in (("delay",trunk.input_projection),("film",policy.encoder),
                                    ("side",trunk.layers[-1].ffn_dropout),("pad",trunk.final_norm)):
                    if name in effects:
                        handle = target.register_forward_hook(hook(name))
                        stack.callback(handle.remove)
                yield h
                if set(counts)!=set(effects) or any(x!=1 for x in counts.values()):
                    raise ValueError("native policy did not run each requested adapter once")
        finally:
            self._active = False

    def forward(self,game,payload,*,target=None,valid=None,reset=None,enabled=True):
        own = game["p0"]["controller"] if isinstance(game,dict) else game.p0.controller
        with self.adapted(payload,reset,enabled=enabled):
            return self.native(game_state_t=game,controller_t=own,reset_mask=reset,
                               padding_mask=valid,controller_t_plus_1=target,
                               valid_position_mask=valid if target is not None else None,
                               return_dict=True)

    def step(self,game,payload,cache,reset,*,previous=None,enabled=True,**kwargs):
        own = game["p0"]["controller"] if isinstance(game,dict) else game.p0.controller
        with self.adapted(payload,reset,previous=previous,enabled=enabled) as h:
            result = self.native.step(game_state_t=game,controller_t=own,cache=cache,
                                      reset_mask=reset,**kwargs)
        return result,h

    def parameters_by_module(self):
        groups = {"frozen":0,"last_block":0,"controller_head":0,"adapters":0}
        for k,p in self.named_parameters():
            if not p.requires_grad:
                groups["frozen"]+=p.numel()
            elif k.startswith("extra."):
                groups["adapters"]+=p.numel()
            elif k.startswith("native.policy.controller_head."):
                groups["controller_head"]+=p.numel()
            elif k.startswith("native.policy.backbone.layers."):
                groups["last_block"]+=p.numel()
            else:
                raise ValueError("unregistered trainable parameter "+k)
        return groups

    def save(self,folder):
        """Refuse overwrites. Keep a plain HF checkpoint usable without any extra flag."""
        folder = Path(folder)
        folder.mkdir(parents=True,exist_ok=False)
        self.native.save_pretrained(folder,safe_serialization=True)
        for name in SOURCE_FILES:
            dest = folder/name
            src = arena_path()/name
            if not dest.exists():
                shutil.copyfile(src,dest)
            if dest.is_symlink() or file_sha(dest)!=file_sha(src):
                raise ValueError("policy source changed during export")
        with (folder/"dwm_extra.pt").open("xb") as out:
            torch.save(self.extra.state_dict(),out)
        files = {f.name:file_sha(f) for f in folder.iterdir() if f.is_file()}
        if not {"config.json","model.safetensors","dwm_extra.pt"}.issubset(files):
            raise ValueError("incomplete native save")
        metadata = dict(schema="dwm-student/1",variant=self.variant,info=self.info,
                        control_schema=CONTROL_SCHEMA,side_width=self.extra.width,
                        fields=list(self.extra.fields),parameters=self.parameters_by_module(),
                        files=files,sha256=files["dwm_extra.pt"])
        publication(folder/"dwm_extra.json",canonical(metadata))
        publication(folder/"dwm_extra.json.sha256",(sha(metadata)+"\n").encode())
        return sha(metadata)


def student_manifest(folder):
    folder = Path(folder)
    path = folder/"dwm_extra.json"
    side = folder/"dwm_extra.json.sha256"
    if folder.is_symlink() or path.is_symlink() or side.is_symlink() or file_sha(path)!=side.read_text().strip():
        raise ValueError("invalid student metadata seal")
    info = json.loads(path.read_bytes())
    if (info["schema"]!="dwm-student/1" or info["control_schema"]!=CONTROL_SCHEMA
            or info["variant"] not in VARIANTS or info["sha256"]!=info["files"]["dwm_extra.pt"]
            or not {"model.safetensors","config.json",*SOURCE_FILES}.issubset(info["files"])):
        raise ValueError("invalid student manifest")
    for name,digest in info["files"].items():
        f = folder/name
        if (not name or Path(name).name!=name or f.is_symlink() or not f.is_file()
                or file_sha(f)!=digest):
            raise ValueError("changed student file "+name)
    return info


def load_student(folder,*,device="cpu",expected=None,native=None):
    """External specifications must opt in explicitly to the requested extra weights."""
    info = student_manifest(folder)
    if expected is not None and info["variant"]!=expected:
        raise ValueError("student specification mismatch")
    if native is None:
        native = new_arena(device,folder)
    model = Student(native,info["variant"],info["info"],info["side_width"]).to(device)
    params = torch.load(Path(folder)/"dwm_extra.pt",map_location=device,weights_only=True)
    model.extra.load_state_dict(params,strict=True)
    if (list(model.extra.fields)!=info["fields"] or model.parameters_by_module()!=info["parameters"]):
        raise ValueError("student features or architecture changed")
    return model.eval()


def spec_variant(opts,*,recurrent=False):
    if opts.get("unc")=="1":
        if opts.get("arm")!="M" or "queue" in opts or "dcode" in opts:
            raise ValueError("uncertainty requires the predicted present")
        return "P"
    if "queue" in opts and opts.get("dcode")!="1":
        raise ValueError("queue without delay code")
    if opts.get("dcode")!="1":
        return None
    if opts.get("own")!="1":
        raise ValueError("direct student requires own feedback")
    choices = {None:"CM","pad":"CQ-pad","full":"CQ-full-rec" if recurrent else "CQ-full"}
    if opts.get("queue") not in choices:
        raise ValueError("unsupported queue option")
    return choices[opts.get("queue")]


def extras_for_spec(native,folder,opts):
    if spec_variant(opts) is None:
        return None
    variant = student_manifest(folder)["variant"]
    selected = spec_variant(opts,recurrent=variant=="CQ-full-rec")
    return load_student(folder,device=next(native.parameters()).device,expected=selected,native=native)
