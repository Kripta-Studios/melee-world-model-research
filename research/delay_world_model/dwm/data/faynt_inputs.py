"""BC inputs from A6's *processed* controls and original game fields.

The controller to classify is u[F+D+1]. The preceding own controller is
u[F+D]. NC61 is built separately and contributes only to the side branch.
An A6 controller is a replay proxy. It is not a recorded policy proposal.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import re
import numpy as np

from dwm.contract import D_TRAIN
from dwm.data import leak, windows
from dwm.registry import access

BUTTONS = ("A", "B", "X", "Y", "Z", "L", "R", "D_UP")
MASKS = (0x100, 0x200, 0x400, 0x800, 0x10, 0x40, 0x20, 0x8)
STICKS = ("joy_x", "joy_y", "cstick_x", "cstick_y")
PLAYER = ("percent", "facing", "x", "y", "action", "invulnerable", "character",
          "jumps_left", "shield_strength", "on_ground")
ITEMS = ("exists", "type", "state", "x", "y")
ITEM_NAMES = ("item_row", "item_owner", "item_type", "item_state", "item_pos_x", "item_pos_y",
              "item_vel_x", "item_vel_y", "item_timer", "item_spawn_id")
NOMINAL = ("buttons_phys", "trig_l_phys", "trig_r_phys", "flags4", "stocks")
COLUMNS = dict(x="pos_x", y="pos_y", shield_strength="shield")


def translated_path(record, root=None):
    """Only the two original Windows folders, anchored at the local E0_DATA."""
    source = PureWindowsPath(record["source_dir"])
    try:
        relative = source.relative_to(PureWindowsPath("D:/melee-data"))
    except ValueError as exc:
        raise ValueError("foreign replay volume") from exc
    if relative.parts not in (("parsed",), ("e1","parsed")):
        raise ValueError("unexpected A6 directory")
    name = record["sha1"]
    if not re.fullmatch(r"[a-f0-9]{40}", name):
        raise ValueError("invalid replay identifier")
    root = Path(os.environ["E0_DATA"] if root is None else root).resolve(strict=True)
    file = root.joinpath(*relative.parts, name+".npz")
    for p in (file, file.parent, file.parent.parent):
        if p.is_symlink():
            raise ValueError("symbolic link in replay path")
    if file.resolve(strict=True) != file or not file.is_file():
        raise ValueError("invalid replay path")
    return file


def verify_game(record, split):
    expected = {"rpar_train":"train", "train":"train", "val_a":"val_a"}.get(split)
    if (expected is None or leak.partition(record["sha1"]) != expected or
            record["split"] != ("train" if expected=="train" else "val")):
        raise access.AccessDenied("non-development game",split)


def numeric_tree(fn, tree):
    if isinstance(tree,dict):
        return {key:numeric_tree(fn,child) for key,child in tree.items()}
    if hasattr(tree, "_asdict"):
        return numeric_tree(fn, tree._asdict())
    return fn(tree)


def controller(packed):
    """Use exactly the farm's unrounded chosen13 codec, vectorized over leading axes."""
    from melee_llm.bots.bot_faynt import controller_of
    x = np.asarray(packed, np.float32)
    if x.shape[-1] != 13 or not np.isfinite(x).all():
        raise ValueError("invalid chosen13")
    return numeric_tree(np.asarray, controller_of(np.moveaxis(x,-1,0)))


def packed_controller(columns, indices, port):
    values = [np.asarray(columns[name][indices,port],np.float32)*.5+np.float32(.5)
              for name in STICKS]
    b = columns["buttons"][indices,port].astype(np.int64)
    values += [columns["trigger"][indices,port]]+[(b & mask)!=0 for mask in MASKS]
    return np.stack(values,axis=-1).astype(np.float32,copy=False)


def _player(columns, index, port):
    def take(name):
        return columns[COLUMNS.get(name,name)][index,port]
    out = {k:np.asarray(take(k),np.float32) for k in ("x","y","shield_strength")}
    out.update(percent=np.asarray(take("percent"),np.float32).astype(np.uint16),
               action=take("action").astype(np.uint16), character=take("character").astype(np.uint8),
               jumps_left=take("jumps_left").astype(np.uint8), facing=take("facing")>0,
               on_ground=~take("airborne").astype(bool), invulnerable=take("hurtbox")!=0)
    out["nana"] = dict(exists=np.zeros_like(out["on_ground"]),
                       **{key:np.zeros_like(value) for key,value in out.items()})
    return out


def _item_stream(ad, columns, n):
    """Faynt tracks 15 slots by identity. The WM observes four owned projectiles."""
    streams = ad.a6_items_by_row(columns)
    slots = {name:np.zeros((n,15),dtype) for name,dtype in
             zip(ITEMS,(bool,np.uint16,np.uint8,np.float32,np.float32),strict=True)}
    identity = np.full((n,15),-1,dtype=np.int64)
    side = np.zeros((n,4,7),dtype=np.float32)
    assigner = ad.ItemAssigner()
    dropped = 0
    for i,items in enumerate(streams):
        if not items and not assigner.item_assignments:
            continue
        if len(set(t.spawn_id for t in items))>15:
            raise ValueError("more active item identities than parser slots")
        labels = assigner.assign([t.spawn_id for t in items])
        for slot,it in zip(labels,items,strict=True):
            identity[i,slot] = it.spawn_id
            for key,field in zip(ITEMS,(True,it.type,it.state,it.x,it.y),strict=True):
                slots[key][i,slot] = field
        owned = sorted((t for t in items if t.owner in (0,1)),key=lambda t:t.spawn_id)
        dropped += max(0,len(owned)-4)
        for k,it in enumerate(owned[:4]):
            side[i,k] = (1,it.owner,it.type,it.x,it.y,it.vx,it.vy)
    return slots,identity,side,dropped


class A6Game:
    """One bounded game. Process projectile assignments in original order before slicing."""
    def __init__(self,columns,*,stage,adapter,first=0,expected=None,real=False,source_sha=None,
                 randall_fn=None):
        self.ad = adapter
        self.stage = int(stage)
        self.stage_index = windows.STAGES.index(self.stage)
        self.real = real
        self.source_sha = source_sha
        ids = np.asarray(columns["frame_id"])
        if ids.ndim!=1 or not np.issubdtype(ids.dtype,np.integer) or not len(ids):
            raise ValueError("invalid frame ids")
        raw = np.flatnonzero(ids>=first)
        if not len(raw) or not np.array_equal(ids[raw],np.arange(first,first+len(raw))):
            raise ValueError("noncontiguous original frame ids")
        if expected is not None and len(raw)!=expected:
            raise ValueError("original and E1 metadata disagree on frame count")
        n = len(ids)
        keys = set(adapter._A6_GAME_KEYS).union(NOMINAL,adapter.E.CONT)
        if any(columns[name].shape!=(n,2) for name in keys):
            raise ValueError("invalid shape of A6 player field")
        if not np.isfinite(np.stack([columns[k] for k in keys],axis=-1)).all():
            raise ValueError("nonfinite original fields")
        if any(np.isin(columns["character"],adapter.ICE_CLIMBERS_INTERNAL).reshape(-1)):
            raise ValueError("Nana is not encoded by this Fox trainer")
        if "item_row" in columns:
            r = np.asarray(columns["item_row"])
            if (r.ndim!=1 or not np.issubdtype(r.dtype,np.integer)
                    or (r<0).any() or (r>=n).any()
                    or any(columns[k].shape!=r.shape for k in ITEM_NAMES)):
                raise ValueError("misaligned projectile stream")
        slots,identity,side,self.dropped = _item_stream(adapter,columns,n)
        self.items = {k:v[raw] for k,v in slots.items()}
        self.item_ids = identity[raw]
        self.columns = {k:columns[k][raw] for k in keys}
        self.ids = ids[raw].astype(np.int64)
        self.n = len(raw)
        self.rows = windows.to_nc61(adapter.a6_frame_to_row(self.columns), side[raw])
        self.randall = np.zeros((self.n,2),np.float32)
        if stage==8:
            if randall_fn is None:
                import melee
                randall_fn = melee.randall_position
            self.randall[:] = [adapter.randall_of(stage,int(f),randall_fn) for f in self.ids]
        if not np.isfinite(self.rows).all() or not np.isfinite(self.randall).all():
            raise ValueError("nonfinite side information")

    def game(self, index, port, *, last_chosen13=None):
        f,p = np.broadcast_arrays(np.asarray(index),np.asarray(port))
        if (not np.issubdtype(f.dtype,np.integer) or not np.issubdtype(p.dtype,np.integer)
                or not np.isin(p,(0,1)).all() or np.any(f<0) or np.any(f>=self.n)):
            raise IndexError("invalid A6 row or perspective")
        p0,p1 = [_player(self.columns,f,who) for who in (p,1-p)]
        x = (packed_controller(self.columns,f,p) if last_chosen13 is None
             else np.asarray(last_chosen13,np.float32))
        if x.shape!=(*f.shape,13):
            raise ValueError("unaligned own feedback")
        p0["controller"] = controller(x)
        p1["controller"] = controller(packed_controller(self.columns,f,1-p))
        zeros = np.zeros(f.shape,np.float32)
        return dict(p0=p0,p1=p1,stage=np.full(f.shape,self.ad.stage_value(self.stage),np.uint8),
                    randall={"x":self.randall[f,0],"y":self.randall[f,1]},
                    fod_platforms={"left":zeros,"right":zeros.copy()},
                    items={k:v[f] for k,v in self.items.items()})

    def bc(self,frames,port,delay,*,side=True):
        """One or more contiguous windows. Only own pad fields may use rows after F."""
        f,p,d = np.broadcast_arrays(*map(np.asarray,(frames,port,delay)))
        if any(not np.issubdtype(v.dtype,np.integer) for v in (f,p,d)) or f.ndim not in (1,2):
            raise ValueError("integer frame, port and delay arrays required")
        if not np.isin(d,D_TRAIN).all() or not np.isin(p,(0,1)).all():
            raise ValueError("forbidden training delay or player")
        if self.real:
            if (f<135).any() or (f+13>=self.n-120).any():
                raise ValueError("replay margin")
        if (f<0).any() or (f+d+1>=self.n).any():
            raise ValueError("incomplete BC alignment")
        previous = packed_controller(self.columns,f+d,p)
        target = controller(packed_controller(self.columns,f+d+1,p))
        game = self.game(f,p,last_chosen13=previous)
        additional = dict(D=d.astype(np.int64,copy=True))
        if side:
            flat = f.ravel()
            slots = flat[:,None]+np.arange(-15,1)
            mask = slots>=0
            win = windows.perspective(self.rows[np.maximum(0,slots)],p.ravel())
            win[~mask] = 0
            step = np.arange(1,13)
            valid = step<=d[...,None]
            qpos = np.where(valid,f[...,None]+step,f[...,None])
            q = self.rows[qpos,p[...,None],windows.FEATURES]
            additional.update(win61=win.reshape(*f.shape,16,2,61),
                              history_mask=mask.reshape(*f.shape,16),
                              stage=np.full(f.shape,self.stage_index,np.int64),
                              own_queue=windows._visible(q,valid),queue_mask=valid)
        return dict(game=game,extra=additional,target=target,valid=np.ones(f.shape,bool))


class Originals:
    """Only metadata from the pinned eligible cohort may determine a file to open."""
    def __init__(self,split,catalog=None,phase="F4-01"):
        if split not in ("train","rpar_train","val_a"):
            raise access.AccessDenied("only authorized BC splits",split)
        if phase=="F4-01":
            if split=="val_a":
                raise access.AccessDenied("train fixtures only",split)
        elif phase in ("F4a","F4b","F4c","F4d"):
            access.require(phase,phase=phase)
        else:
            raise access.AccessDenied("unexpected training phase",phase)
        self.phase,self.split = phase,split
        access.require(split,phase=phase)
        catalog = catalog or leak.Catalog()
        self.games = tuple(dict(g) for g in catalog.selection(split))
        self.index_sha = leak.cohort_key(self.games)
        self.authority = {g["sha1"]:dict(g) for g in self.games}
        self.ad = leak.e1_module("adapter_faynt")

    def read(self, record):
        verify_game(record,self.split)
        digest = record["sha1"]
        if self.authority.get(digest)!=record:
            raise ValueError("replay not in the signed split")
        access.require(self.split,phase=self.phase,game_sha=digest)
        path = translated_path(record)
        blob = path.read_bytes()
        source_sha = hashlib.sha256(blob).hexdigest()
        with np.load(io.BytesIO(blob),allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"]))
            ports = meta["ports"]
            if (meta["sha1"]!=digest or meta["stage"]!=record["stage"] or len(set(ports))!=2
                    or len(ports)!=2 or any(type(p)is not int or p not in range(4) for p in ports)):
                raise ValueError("wrong identity, ports or stage in A6")
            names = set(self.ad._A6_GAME_KEYS).union(self.ad.E.CONT,NOMINAL,{"frame_id","meta_json"})
            if "item_row" in z.files:
                names.update(ITEM_NAMES)
            columns = {k:z[k] for k in sorted(names)}
        return A6Game(columns,stage=record["stage"],expected=record["n"],real=True,
                      source_sha=source_sha,adapter=self.ad)


def to_tensors(tree,device="cpu"):
    import torch
    def move(value):
        a = np.asarray(value)
        if a.dtype in (np.uint16,np.uint32):
            a = a.astype(np.int64)
        if not a.flags.writeable or not a.flags.c_contiguous:
            a = a.copy()
        return torch.from_numpy(a).to(device)
    return numeric_tree(move,tree)
