"""Training-only normalization and vocabulary. Streaming over complete games."""
from pathlib import Path
import numpy as np
from dwm.data.leak import train_only, cohort_key, authority


def iter_games(blk):
    if blk._packed is not None:
        for i, g in enumerate(blk.games):
            start = int(blk.starts[i])
            arr = blk._packed[start:start+g["n"]]
            yield i, arr[:, :66].reshape(-1,2,33), arr[:, 66:].reshape(-1,4,7)
    else:
        for i, rows, items, _ in blk.chunks():
            yield i, rows, items


class Column:
    """Expose one NC33 field to the E0 vocabulary builder without stacking games."""
    def __init__(self, read, column, dtype):
        self.read, self.column, self.dtype = read, column, dtype

    def __getitem__(self, key):
        original = self.read(key)[...,self.column]
        typed = original.astype(self.dtype)
        if not np.array_equal(typed, original):
            raise ValueError("invalid coded replay field")
        return typed


class Norm:
    """Merge centered sums of squares in float64. No cross-game differences."""
    def __init__(self):
        self.n = 0
        self.avg = self.ss = 0.

    def add(self, rows):
        x = rows.reshape(-1,12).astype(np.float64)
        n = len(x)
        if not n:
            return
        mean = x.mean(axis=0)
        delta = mean - self.avg
        self.ss = self.ss + np.square(x-mean).sum(axis=0) + np.square(delta)*self.n*n/(self.n+n)
        self.avg = self.avg + delta*n/(self.n+n)
        self.n += n

    def std(self):
        return np.maximum(1.e-3, np.sqrt(self.ss/(self.n-1))).astype(np.float32).tolist()


def fit(blk):
    train_only(blk.games)
    if blk.split not in ("train", "rpar_train"):
        raise ValueError("unapproved training partition")
    e = authority()
    import floors
    if Path(floors.__file__).resolve() != (Path(e.PILOT)/"e0/models/floors.py").resolve():
        raise ValueError("unexpected vocabulary builder")
    frames, differences = Norm(), Norm()
    games = [dict(g,start=int(start)) for g,start in zip(blk.games,blk.starts)]
    stream = iter_games(blk)
    current, rows = None, None

    def read(key):
        nonlocal current, rows
        if key != current:
            i, rows, _ = next(stream)
            g = games[i]
            if key != slice(g["start"],g["start"]+g["n"]) or len(rows) != g["n"]:
                raise ValueError("E0 vocabulary requested an inconsistent game")
            frames.add(rows[..., :12])
            differences.add(np.diff(rows[..., :12], axis=0))
            current = key
        return rows

    cols = dict(action=e.I_ACT, joy_x=e.CTRL0+8, joy_y=e.CTRL0+9,
                cstick_x=e.CTRL0+10, cstick_y=e.CTRL0+11)
    voc = floors.build_vocab({key:Column(read,c,e.C.DTYPES[key]) for key,c in cols.items()},games)
    if next(stream,None) is not None or frames.n != int(blk.lengths.sum())*2:
        raise ValueError("incomplete training pass")
    return dict(train_index_sha=cohort_key(blk.games), train_games=len(blk.games), train_rows=frames.n//2,
                stats=dict(mu=frames.avg.astype(np.float32).tolist(),sd=frames.std(),dsd=differences.std()),
                vocab=voc)


def other_rate(blk, vocab):
    known = np.array(vocab["actions"])
    n, extra = 0, 0
    for _, rows, _ in iter_games(blk):
        values = rows[...,12]
        n += values.size
        extra += int((~np.isin(values, known)).sum())
    return extra/n
