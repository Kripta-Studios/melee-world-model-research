"""Version 1 of bounded replay windows. The mixed replay files are never mapped as a whole."""
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np

from dwm.contract import D_TRAIN, LOSS_STEPS_DENSE12, assert_d_allowed
from dwm.data.leak import authority, Catalog, cohort_key, partition, CACHE_SHA, ITEMS_SHA
from dwm.registry import access
from dwm.registry.records import sha, file_sha, canonical, publication

STAGES = (2, 3, 8, 28, 31, 32)
FEATURES = slice(18, 32)
MAX_CHUNK = 65536
QUEUE_REGIME = "proxy offline"


def to_nc61(rows33, items):
    raw = np.asarray(rows33, dtype=np.float32)
    objects = np.asarray(items, dtype=np.float32)
    if raw.shape[-2:] != (2, 33) or objects.shape != (*raw.shape[:-2], 4, 7):
        raise ValueError("expected [...,2,33] and matching [...,4,7]")
    output = np.empty((*raw.shape[:-1], 61), np.float32)
    output[..., :33] = raw
    output[..., 33:] = objects.reshape(*raw.shape[:-2], 1, 28)
    return output


def perspective(x, slot):
    arr = np.asarray(x)
    flip = np.asarray(slot)
    if arr.ndim < 3 or arr.shape[-2:] != (2,61) or flip.shape != (len(arr),) or not np.isin(flip, [0,1]).all():
        raise ValueError("invalid perspective")
    result = arr.copy()
    swap = flip.astype(bool)
    if swap.any():
        subset = arr[swap, ..., ::-1, :].copy()
        active = subset[..., 33::7] > .5
        owner = subset[..., 34::7]
        owner[active] = 1-owner[active]
        result[swap] = subset
    return result


class Field:
    """Open the header only. Map exact, caller-authorized row spans on demand."""
    def __init__(self, path, shape, dtype, stack):
        if path.is_symlink() or not path.is_file():
            raise ValueError("invalid field path")
        self.file = stack.enter_context(path.open("rb"))
        version = np.lib.format.read_magic(self.file)
        header = {(1,0):np.lib.format.read_array_header_1_0, (2,0):np.lib.format.read_array_header_2_0}
        if version not in header:
            raise ValueError("unexpected NPY version")
        actual, fortran, found = header[version](self.file)
        if fortran or actual != shape or np.dtype(dtype) != found or found.hasobject:
            raise ValueError(f"field layout mismatch {path.name}")
        self.shape, self.dtype = shape, found
        self.row_size = int(np.prod(shape[1:])) * found.itemsize
        self.offset = self.file.tell()
        if path.stat().st_size != self.offset + self.row_size*shape[0]:
            raise ValueError("truncated or extended NPY")
        self.file.seek(0)
        self.header_sha = hashlib.sha256(self.file.read(self.offset)).hexdigest()

    def map_span(self, offset, length):
        if not (0 <= offset < offset+length <= self.shape[0]):
            raise ValueError("outside authorized spans")
        return np.memmap(self.file, mode="r", dtype=self.dtype, offset=self.offset+offset*self.row_size,
                         shape=(length,*self.shape[1:]))


class ReplayBlock:
    """Selection-local frame indices only. Each span must be within its own game."""
    real = True

    def __init__(self, catalog, split, limit=None):
        self.catalog, self.split = catalog, split
        self.games = access.load_split(split, catalog.selection, split, limit,
                                       phase="F1" if split not in access.B_SPLITS else "F2-09b")
        self.index_sha = cohort_key(self.games)
        self.lengths = np.asarray([g["n"] for g in self.games], np.int64)
        self.starts = self.lengths.cumsum()-self.lengths
        self.stages = np.array([STAGES.index(g["stage"]) for g in self.games], np.int64)
        self.stack = ExitStack()
        self.closed = False
        self._raw = None
        self._packed = None
        self.inputs = dict(index=CACHE_SHA, sidecar_index=ITEMS_SHA, selection=self.index_sha,
                           correspondence=catalog.layout_sha)
        self._eligible = np.array([g["start"] for g in self.games], np.int64)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.closed = True
        self._packed = None
        self.stack.close()

    def _open(self):
        if self.closed:
            raise ValueError("closed replay block")
        if self.split in access.B_SPLITS and not access._CLOSURE.get():
            raise access.AccessDenied("single STOP-B closure", self.split)
        if self._raw is None:
            e = authority()
            base, side, n = self.catalog.base, self.catalog.side, self.catalog.n_rows
            self.raw_rows = e.raw_rows
            self._raw = {k: Field(base/(k+".npy"), (n,2), e.C.DTYPES[k], self.stack) for k in e.C.ALL_FIELDS}
            self._raw["projectiles"] = Field(side/"projectiles.npy", (n,4,7), "f4", self.stack)
        return self._raw

    def raw(self, game, first, last):
        if game < 0 or game >= len(self.games) or not 0 <= first < last <= self.lengths[game]:
            raise IndexError("span crosses game")
        start = int(self._eligible[game]) + first
        fields = self._open()
        return {name:field.map_span(start, last-first) for name,field in fields.items()}

    def chunks(self, limit=MAX_CHUNK, *, fingerprint=False):
        """Batches of complete adjacent authorized games. Segment hashes are
        calculated before decoding and do not include any unselected bytes."""
        fields = self._open()
        game, total = 0, len(self.games)
        while game < total:
            start, end = int(self._eligible[game]), game+1
            n = int(self.lengths[game])
            while end < total and self._eligible[end] == start+n and n+self.lengths[end] <= limit:
                n += int(self.lengths[end])
                end += 1
            raw = {name:field.map_span(start,n) for name,field in fields.items()}
            row = self.raw_rows(raw)
            for i in range(game,end):
                left = int(self._eligible[i])-start
                r = slice(left, left+int(self.lengths[i]))
                checks = {k:hashlib.sha256(memoryview(v[r])).hexdigest() for k,v in raw.items()} if fingerprint else {}
                yield i, row[r], raw["projectiles"][r], checks
            del raw, row
            game = end

    def gather(self, game, local):
        """Bounded batch gather. Compact memmap fast path for repeated training."""
        validate_indices(self, game, local)
        if self._packed is not None:
            rows = self._packed[self.starts[game, None] + local]
            return to_nc61(rows[..., :66].reshape(*local.shape, 2, 33), rows[..., 66:].reshape(*local.shape,4,7))
        output = np.empty((*local.shape,2,61), dtype=np.float32)
        for i in np.unique(game):
            where = np.flatnonzero(game == i)
            offsets = local[where]
            start, stop = int(offsets.min()), int(offsets.max())+1
            data = self.raw(i, start, stop)
            values = self.raw_rows(data)
            output[where] = to_nc61(values[offsets-start], data["projectiles"][offsets-start])
        return output

    def attach(self, location):
        if self.closed or location != destination(self):
            raise ValueError("unexpected derivative source")
        access.require(self.split, phase="F1")
        source = location/"rows.npy"
        manifest = location/"manifest.json"
        if source.is_symlink() or manifest.is_symlink():
            raise ValueError("invalid local cache path")
        desc = json.loads(manifest.read_bytes())
        if desc["inputs"] != self.inputs or desc["split"] != self.split or desc["schema"] != "dwm-replay/1":
            raise ValueError("stale or foreign materialization")
        digest = file_sha(source)
        if digest != desc["sha256"]:
            raise ValueError("packed data changed")
        self._packed = np.load(source, mmap_mode="r", allow_pickle=False)
        if self._packed.shape != (int(self.lengths.sum()),94) or self._packed.dtype != np.float32:
            raise ValueError("wrong materialized shape")
        self.inputs.update(rows=digest, manifest=file_sha(manifest))

    def use_prefix(self, parent):
        """A restricted view can reuse a verified derivative only if the game records match."""
        if (self.closed or parent.closed or parent._packed is None or
                (self.split, parent.split) not in {("rpar_train","rpar_train"), ("val_a","val_a"),
                                                   ("rpar_val_a","val_a")} or
                self.index_sha != cohort_key(parent.games[:len(self.games)])):
            raise ValueError("invalid compact replay prefix")
        self._packed = parent._packed[:int(self.lengths.sum())]
        self.inputs.update(rows=parent.inputs["rows"], manifest=parent.inputs["manifest"],
                           prefix_source=parent.index_sha)


def load_cache(split, *, limit=None, catalog=None, packed=True):
    """The access hook must run even before loading an existing derivative."""
    access.require(split, phase="F1", record=False)
    blk = ReplayBlock(catalog or Catalog(), split, limit)
    if packed and split in {"rpar_train","val_a","rpar_val_a"}:
        loc = destination(blk)
        if (loc/"manifest.json").is_file():
            blk.attach(loc)
        elif split == "rpar_val_a" or limit is not None:
            base_split = "val_a" if split == "rpar_val_a" else split
            with ReplayBlock(blk.catalog, base_split) as full:
                root = destination(full)
                if (root/"manifest.json").is_file():
                    full.attach(root)
                    blk.use_prefix(full)
    return blk


def destination(blk):
    cache = Path(os.environ["E0_DATA"])/"cache"
    folder = cache/"dwm_windows_v1"/blk.split/blk.index_sha
    if folder.resolve() != cache.resolve()/"dwm_windows_v1"/blk.split/blk.index_sha:
        raise ValueError("foreign materialization root")
    return folder


def pack(blk):
    """Exclusive derivative on D. No original field is modified, truncated or removed."""
    if not isinstance(blk, ReplayBlock) or blk.split not in ("rpar_train","val_a"):
        raise ValueError("only development cohorts are materialized")
    folder = destination(blk)
    if (folder/"manifest.json").is_file():
        blk.attach(folder)
        return
    root = Path(os.environ["E0_DATA"])/"cache"
    required = int(blk.lengths.sum())*376
    if shutil.disk_usage(root).free < required+2_000_000_000:
        raise OSError("insufficient free space on replay volume")
    folder.mkdir(parents=True, exist_ok=False)
    rows = folder/"rows.npy"
    fields = blk._open()
    by_file = {k:dict(header_sha=f.header_sha, shape=list(f.shape), dtype=f.dtype.str,
                      offset=f.offset, order="C", row_size=f.row_size, segments=[], verified_full=False)
               for k, f in fields.items()}
    with rows.open("xb") as target:
        np.lib.format.write_array_header_1_0(target, dict(descr=np.dtype("f4").str, fortran_order=False,
                                              shape=(int(blk.lengths.sum()),94)))
        for i, raw, items, hashes in blk.chunks(fingerprint=True):
            g = blk.games[i]
            joined = np.empty((g["n"],94), np.float32)
            joined[:, :66] = raw.reshape(-1,66)
            joined[:, 66:] = items.reshape(-1,28)
            if not np.isfinite(joined).all():
                raise ValueError("nonfinite replay field")
            target.write(memoryview(joined))
            for k, digest in hashes.items():
                by_file[k]["segments"].append([g["start"], g["n"], g["sha1"], digest])
        target.flush()
        os.fsync(target.fileno())
    for name, metadata in by_file.items():
        metadata["segments"].sort()
        root_digest = ITEMS_SHA if name=="projectiles" else CACHE_SHA
        metadata["authorized_segments_sha256"] = sha(dict(index=root_digest, layout=metadata))
    info = dict(schema="dwm-replay/1", inputs=blk.inputs, split=blk.split, regenerable=True, segment_columns=["start","length","game_sha1","sha256"], by_file=by_file,
                length=int(blk.lengths.sum()), sha256=file_sha(rows))
    publication(folder/"manifest.json", canonical(info))
    blk.attach(folder)


def validate_indices(blk, game, local):
    if (getattr(blk, "closed", False) or local.ndim != 2 or game.shape != (len(local),)
            or not np.issubdtype(game.dtype, np.integer) or not np.issubdtype(local.dtype, np.integer)
            or (game < 0).any() or (game >= len(blk.lengths)).any()
            or (local < 0).any() or (local >= blk.lengths[game,None]).any()):
        raise IndexError("invalid or cross-game span")


class ArrayBlock:
    """Synthetic fixture with the same gather API. No file or corpus access."""
    real = False

    def __init__(self, rows, items=None, stage=31):
        if not isinstance(rows, (tuple,list)):
            rows = [rows]
            items = [items] if items is not None else None
        self.lengths = np.array([len(x) for x in rows])
        self.starts = self.lengths.cumsum()-self.lengths
        self.stages = np.full(len(rows), STAGES.index(stage), np.int64)
        self.games = [dict(sha1=f"{i:040x}", n=len(x), start=int(self.starts[i]), stage=stage)
                      for i,x in enumerate(rows)]
        self.rows = []
        for i, x in enumerate(rows):
            if x.shape[-1] == 61:
                self.rows.append(np.asarray(x, dtype=np.float32))
            else:
                proj = np.zeros((len(x),4,7)) if items is None else items[i]
                self.rows.append(to_nc61(x, proj))

    def gather(self, game, local):
        validate_indices(self, game, local)
        return np.stack([self.rows[g][r] for g,r in zip(game, local)])


def eval_anchors(blk, D, stride=4, margin=120, seed=20261212, count=16):
    """Columns are local game number and local F. Share support across all D."""
    if blk.real:
        access.require(blk.split, phase="F2-09b" if blk.split in access.B_SPLITS else "F1")
        assert_d_allowed(D, "evaluation")
        e = authority()
        if e.ANCHOR_HIST != 16 or e.ANCHOR_STRIDE != 4 or stride != e.ANCHOR_STRIDE or margin < 120:
            raise ValueError("non-canonical replay anchor design")
    if stride <= 0 or count <= 0 or margin < 0 or not 0 <= D <= 18:
        raise ValueError("invalid anchor design")
    rng = np.random.default_rng(seed)
    anchors = []
    for i, g in sorted(enumerate(blk.games), key=lambda x:x[1]["sha1"]):
        candidates = (margin + e.anchors(g["n"]-2*margin, hist=16, h_max=19) if blk.real
                      else np.arange(15+margin, g["n"]-margin-19, stride, dtype=np.int64))
        if len(candidates) < count:
            raise ValueError("insufficient anchors, game cannot be silently replaced")
        chosen = rng.choice(candidates, count, replace=False)
        anchors.extend((i, int(f)) for f in chosen)
    return np.asarray(anchors, dtype=np.int64)


@dataclass(frozen=True)
class Selection:
    game: np.ndarray
    anchor: np.ndarray
    port: np.ndarray
    delay: np.ndarray


def draw(blk, rng, batch, choices, hist, Dmax, margin=120):
    """Uniform over eligible training frames, independent player and delay."""
    low = (max(16,hist) if blk.real else hist)-1+margin
    valid = blk.lengths-margin-Dmax-1-low
    if np.any(valid <= 0):
        raise ValueError("replay too short for requested design")
    prefix = valid.cumsum()
    ids = rng.integers(prefix[-1], size=batch)
    game = np.searchsorted(prefix, ids, side="right")
    anchor = low+ids-(prefix-valid)[game]
    return Selection(game,anchor,rng.integers(2, size=batch), rng.choice(choices,batch))


def _validate(blk, sel, batch, Dmax, choices):
    if any(v.shape != (batch,) or not np.issubdtype(v.dtype, np.integer)
           for v in (sel.game, sel.anchor, sel.delay, sel.port)):
        raise ValueError("incorrect batch shape")
    if batch < 1 or Dmax < 0 or not choices or any(d < 0 or d > Dmax for d in choices):
        raise ValueError("invalid queue width or delay")
    if not np.isin(sel.delay, choices).all() or not np.isin(sel.port, (0,1)).all():
        raise ValueError("unexpected port or delay")
    if blk.real:
        for d in set(choices):
            assert_d_allowed(int(d), "sample_windows")
        if np.any(sel.anchor < 135) or np.any(sel.anchor+Dmax+1 >= blk.lengths[sel.game]-120):
            raise ValueError("training or evaluation margin violated")
    validate_indices(blk,sel.game,sel.anchor[:,None])
    validate_indices(blk,sel.game,(sel.anchor+sel.delay+1)[:,None])


def _visible(raw, mask):
    return np.concatenate([np.where(mask[...,None], raw, 0), mask[...,None].astype(np.float32)], axis=-1)


def model_inputs(batch):
    # Deliberately omit labels, the opponent oracle, indices, seeds and provenance.
    return {k:batch[k] for k in ("win61","history_mask","stage","own_queue","queue_mask","D")}


def freeze_labels(batch):
    """Reusable detached supervision for the selective poisoning experiment."""
    return dict(own_queue14=batch["own_queue14"].copy(), u_star=batch["u_star"].copy(),
                targets={k:x.copy() for k,x in batch["targets"].items()})


def state_chain(chain, D):
    if type(D) is not int or D < 0 or chain.shape[-2] < D:
        raise ValueError("short action chain")
    return chain[..., :D, :]


def sample_windows(blk, rng, batch, D_choices=D_TRAIN, hist=16, Dmax=12,
                   loss_steps=LOSS_STEPS_DENSE12, oracle=False, *, selection=None, frozen=None):
    """Construct only this batch. F is the final observed state. Inputs may also
    include one's authorized proxy queue. Future states are detached labels.
    """
    if frozen is not None and (oracle or blk.real):
        raise ValueError("frozen labels are a non-oracle synthetic diagnostic")
    choices = tuple(D_choices)
    if hist < 1 or any(type(i) is not int or i < 1 for i in loss_steps):
        raise ValueError("invalid history or label horizons")
    sel = selection or draw(blk,rng,batch,choices,hist,Dmax)
    _validate(blk, sel, batch, Dmax, choices)
    if blk.real and np.any(sel.anchor < hist-1+120):
        raise ValueError("history crosses replay margin")
    g, f, d = sel.game, sel.anchor, sel.delay
    history = f[:,None] + np.arange(1-hist,1)
    valid = history >= 0
    queue_mask = np.arange(1,Dmax+1)[None,:] <= d[:,None]
    indices = np.maximum(0, history)
    if frozen is None:
        steps = np.arange(1,Dmax+2)[None,:]
        extra = np.where(steps <= d[:,None]+1, f[:,None]+steps, f[:,None])
        indices = np.concatenate([indices,extra],axis=1)
    rows = perspective(blk.gather(g,indices), sel.port)
    win = np.where(valid[:,:,None,None], rows[:,:hist], 0)
    if frozen is not None:
        raw = np.array(frozen["own_queue14"], copy=True)
        target = np.array(frozen["u_star"], copy=True)
    else:
        raw = rows[:, hist:hist+Dmax, 0, FEATURES].copy()
        target = rows[np.arange(batch), hist+d, 0, FEATURES].copy()
    if raw.shape != (batch,Dmax,14) or target.shape != (batch,14):
        raise ValueError("incorrect control layout")
    queue = _visible(raw, queue_mask)
    out = dict(win61=win, history_mask=valid, stage=blk.stages[g], D=d.copy(), own_queue=queue,
               own_queue14=queue[..., :14].copy(), queue_mask=queue_mask, u_star=target,
               queue_regime=QUEUE_REGIME, targets={}, target_mask={})
    if oracle:
        out["opp_seq_true"] = _visible(rows[:,hist:hist+Dmax,1,FEATURES], queue_mask)
    for i in loss_steps:
        mask = i <= d
        values = np.zeros((batch,2,61), dtype=np.float32)
        if mask.any():
            if frozen is None:
                values[mask] = rows[mask,hist+i-1]
            else:
                values[mask] = frozen["targets"][i][mask]
        out["targets"][i] = values
        out["target_mask"][i] = mask
    return out
