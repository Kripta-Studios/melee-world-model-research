"""SIM-TRAJ recording. All times except frame_id are ages relative to reset.

The row for F contains the two proposals made *about* F. A classical Faynt
decides at F, a Present policy at F+D. Both must send that proposal at F+D.
The row for t also contains what physically arrived at t and was sent at t.
The additional terminal row has an applied input but no outgoing input.

application_frame[F, player] = (scheduled age, observed age), with -1 for
an absent value. available_mask['application_frame'] means actually observed.
Unavailable controls have zero storage and MUST NOT be used as neutral labels.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib

import numpy as np

from .raw_control import PhysicalCodec, decode_raw
from . import simlog_schema as schema
from .simlog_io import (budget, main, publish, read_game, read_manifest, verify,
                        write_fragment)
from .simlog_schema import check_rival

__all__ = ["SimLog", "check_rival", "read_manifest", "read_game", "verify", "budget",
           "second_perspective"]


@lru_cache(maxsize=1)
def _adapter():
    from .leak import e1_module
    return e1_module("adapter_faynt")


def _frame(state_row, applied_row):
    """Rebuild the physical GameState, without reading any actor's parser.

    The only history-dependent flag in StateBuilder is moonwalkwarning,
    which does not enter NC33 or the item sidecar.
    """
    from farm.common import sim_stages
    from farm.present_adapter import gamestate_to_row
    from melee_llm.sim.state import StateBuilder
    from .history import projectiles

    stage = sim_stages()[int(state_row["stage_id"])]
    gs = StateBuilder(stage, [1, 2]).build(state_row, applied_row)
    return gs.frame, gamestate_to_row(gs, (1, 2)), projectiles(_adapter().gamestate_items(gs, (1, 2)))


@dataclass
class _Row:
    age: int
    frame_id: int
    rows: np.ndarray
    items: np.ndarray
    done: bool
    applied: np.ndarray | None
    sent: np.ndarray | None = None
    choices: list = field(default_factory=lambda: [None, None])

    def store(self, batch, j, delays, last):
        batch["frame_age"][j], batch["frame_id"][j] = self.age, self.frame_id
        batch["rows"][j], batch["items"][j] = self.rows, self.items
        batch["delay"][j] = delays
        batch["reset"][j] = self.age == 0
        batch["active"][j], batch["done"][j] = not self.done, self.done
        mask = batch["available_mask"][j]
        if self.sent is not None:
            batch["sent_raw"][j] = self.sent
            mask["sent_raw"] = True
        if self.applied is not None:
            batch["applied_raw"][j] = self.applied
            for p in (0, 1):
                batch["applied14"][j, p] = decode_raw(self.applied[p])
            mask["applied_raw"] = mask["applied14"] = True
        for p, choice in enumerate(self.choices):
            if choice is None:
                continue
            packed, raw = choice
            batch["chosen13"][j, p] = packed
            batch["chosen14"][j, p] = decode_raw(raw)
            batch["decision_id"][j, p] = self.age
            due = self.age + delays[p] + 1
            batch["application_frame"][j, p] = (due, due if due <= last else -1)
            mask["chosen13"][p] = mask["chosen14"][p] = mask["decision_id"][p] = True
            mask["application_frame"][p] = due <= last


class _Game:
    def __init__(self, root, entry, chunk):
        self.root, self.entry, self.chunk = root, entry, chunk
        self.delay, self.kinds = entry["delay"], entry["kinds"]
        self.tail = max(d for d, kind in zip(self.delay, self.kinds) if kind in schema.LOCAL)
        self.pending = deque()
        self.codec = {}
        self.traj = hashlib.sha256()
        self.dtype = None

    @property
    def current(self):
        return self.pending[-1]

    def start_row(self, state, applied=None, done=False):
        age = self.current.age + 1 if self.pending else 0
        if "stage_id" in (getattr(getattr(state, "dtype", None), "names", None) or ()):
            if int(state["stage_id"]) != self.entry["match_config"]["stage"]:
                raise ValueError("SIM stage changed")
        frame_id, rows, items = _frame(state, applied)
        if age and frame_id != self.current.frame_id + 1:
            raise ValueError("noncontiguous physical SIM frames")
        if (rows.shape != (2, 33) or items.shape != (4, 7)
                or not np.isfinite(rows).all() or not np.isfinite(items).all()):
            raise ValueError("invalid physical frame")
        players = applied["players"][:2].copy() if applied is not None else None
        self.pending.append(_Row(age, int(frame_id), rows.copy(), items.copy(), bool(done), players))
        # A later Present decision can still fill F=t-D. Do not seal a row
        # until every local proposal's scheduled application is known.
        if len(self.pending) > self.chunk + self.tail:
            self.flush(self.chunk)
        if done:
            while self.pending:
                self.flush(min(len(self.pending), self.chunk))
            self.entry.update(frames=age + 1, traj_hash=self.traj.hexdigest())

    def choose(self, p, packed, seat=None):
        d = self.delay[p] if self.kinds[p] == "present" else 0
        age = self.current.age
        if self.kinds[p] not in schema.LOCAL or age < d:
            raise ValueError("unexpected proposal from an unobservable seat")
        row = self.pending[-1-d]
        if seat is not None and (self.kinds[p] != "present" or seat.generation != self.entry["generation"]
                or seat.logical_frame != row.age or seat.physical_frame != age):
            raise ValueError("stale or misrouted SIM decision")
        if row.choices[p] is not None:
            raise ValueError("duplicate logical decision")
        value = np.asarray(packed, dtype=np.float32).copy()
        if value.shape != (13,) or not np.isfinite(value).all() or not np.array_equal(value, packed):
            raise ValueError("invalid packed Faynt controller")
        if p not in self.codec:
            self.codec[p] = PhysicalCodec(p + 1)
        row.choices[p] = (value, self.codec[p].raw(value))

    def send(self, players):
        t = self.current.age
        if self.dtype is not None and self.dtype != players.dtype:
            raise ValueError("changed SIM controller dtype")
        self.dtype = players.dtype
        for p, kind in enumerate(self.kinds):
            if kind not in schema.LOCAL:
                continue
            d = self.delay[p]
            if kind != "present" and self.current.choices[p] is None:
                raise ValueError("missing classical Faynt decision")
            if t < d:
                if any(players[p][k] != 0 for k in schema.RAW_KEYS):
                    raise ValueError("non-neutral warm-up")
                continue
            decision = self.pending[-1-d].choices[p]
            if decision is None:
                raise ValueError("missing decision at emission")
            expected = decision[1]
            if any(players[p][k] != expected[k] for k in schema.RAW_KEYS):
                raise ValueError("chosen controller differs from the physical emission")
        self.current.sent = players.copy()
        self.traj.update(players.tobytes())

    def flush(self, n):
        last = self.current.age
        arrays = schema.frame_arrays(n, self.dtype)
        for j in range(n):
            self.pending.popleft().store(arrays, j, self.delay, last)
        write_fragment(self.root, self.entry, arrays)


def _mask(x, lanes):
    m = np.asarray(x)
    if m.shape != (lanes,) or m.dtype != np.bool_:
        raise ValueError("expected a boolean lane mask")
    return m


class SimLog:
    """One writer for both ports. No references to brains, queues or the engine.

    delays and kinds use physical [lane, port-1] order. match_configs and
    metadata contain one detached record per lane. reset starts generation 1
    and can subsequently restart only terminal lanes with fresh configs.
    """
    def __init__(self, root, *, match_configs, delays, kinds, metadata, rival_spec,
                 rival_sha=None, chunk_frames=256):
        self._remote = schema.rival_identity(rival_spec, rival_sha)
        self._chunk = schema.integer(chunk_frames, 1, schema.MAX_CHUNK)
        self._lanes = schema.integer(len(match_configs), 1)
        self._delays = schema.portable(delays.tolist() if isinstance(delays, np.ndarray) else delays)
        self._kinds = schema.portable(kinds.tolist() if isinstance(kinds, np.ndarray) else kinds)
        if len(self._delays) != self._lanes or len(self._kinds) != self._lanes:
            raise ValueError("missing SIM seat metadata")
        self._manifest = dict(schema=schema.SCHEMA, lanes=self._lanes, chunk_frames=self._chunk,
                              rival_spec=rival_spec, rival_sha=rival_sha, games=[], regenerable=False)
        self._active = [None] * self._lanes
        self._generation = [0] * self._lanes
        self._entries = [self._entry(i, match_configs, metadata) for i in range(self._lanes)]
        technical = all(schema.phase_of(x["match_config"]["seed"], x["metadata"].get("phase"))
                        == "F0-smoke" for x in self._entries)
        self._root = schema.directory(root, writing=True, technical=technical)
        self._stepping = self._closed = False

    def _entry(self, i, configs, meta):
        if len(configs) != self._lanes or len(meta) != self._lanes:
            raise ValueError("one SIM launch record required per lane")
        config, metadata = schema.portable(configs[i]), schema.portable(meta[i])
        kinds, d = self._kinds[i], self._delays[i]
        schema.validate_game(config, metadata, d, kinds, self._manifest["rival_spec"],
                             self._manifest["rival_sha"], self._remote)
        if not any(k in schema.LOCAL for k in kinds):
            raise ValueError("a local Faynt policy is required")
        return dict(lane=i, generation=self._generation[i] + 1, match_config=config, metadata=metadata,
                    delay=d, kinds=kinds, fragments=[])

    def _ready(self):
        if self._closed or self._stepping:
            raise ValueError("SIM recorder closed or still waiting for post_step")

    def reset(self, state, active=None, *, match_configs=None, metadata=None):
        self._ready()
        start = np.ones(self._lanes, bool) if active is None else _mask(active, self._lanes)
        if len(state) != self._lanes or (match_configs is None) != (metadata is None):
            raise ValueError("incomplete SIM reset")
        for i in np.flatnonzero(start).tolist():
            if self._active[i] is not None or (self._generation[i] and match_configs is None):
                raise ValueError("restart requires a completed lane and a new match configuration")
            entry = self._entries[i] if match_configs is None else self._entry(i, match_configs, metadata)
            game = _Game(self._root, entry, self._chunk)
            game.start_row(state[i])
            self._active[i] = game
            self._generation[i] = entry["generation"]
            self._manifest["games"].append(entry)

    def _record(self, lane, port, values, seat=None):
        i = schema.integer(lane, 0, self._lanes-1)
        p = schema.integer(port, 1, 2)-1
        game = self._active[i]
        if game is not None:
            game.choose(p, values, seat)
        elif seat is not None or not self._generation[i]:
            raise ValueError("decision outside an active game")

    def observe(self, decision, truth):
        """Only routing and a detached controller are needed, never the truth batch."""
        self._ready()
        for seat, values in zip(decision.seats, decision.chosen13, strict=True):
            self._record(seat.lane, seat.port, values, seat)

    def choose(self, seats, chosen13):
        """Snapshot packed classic proposals immediately after act, before stepping."""
        self._ready()
        for (lane, port), values in zip(seats, chosen13, strict=True):
            self._record(lane, port, values)

    def pre_step(self, inputs):
        self._ready()
        players = schema.raw_players(inputs, self._lanes)
        if not any(self._active):
            raise ValueError("no active SIM game")
        self._stepping = True
        for i, game in enumerate(self._active):
            if game is not None:
                game.send(players[i])

    def post_step(self, state, applied, done):
        if not self._stepping or self._closed or len(state) != self._lanes:
            raise ValueError("missing SIM pre_step or physical state")
        terminal = _mask(done, self._lanes)
        players = schema.raw_players(applied, self._lanes)
        for i, game in enumerate(self._active):
            if game is None:
                if terminal[i]:
                    raise ValueError("repeated SIM terminal")
                continue
            if game.dtype != players.dtype or not np.array_equal(game.current.sent, players[i]):
                raise ValueError("applied controller differs from sent controller")
            game.start_row(state[i], applied[i], terminal[i])
            if terminal[i]:
                self._active[i] = None
        self._stepping = False

    def close(self):
        """Never publish a truncated run as a completed recording."""
        if not self._closed:
            self._ready()
            if any(self._active) or not all(self._generation):
                raise ValueError("missing terminal SIM observations")
            publish(self._root, self._manifest)
            self._closed = True


def second_perspective(game, F, port=2):
    """Rebuild Q_F from the player's own applications at F+1..F+D.

    Return None for a remote player or a censored decision. No opponent
    input beyond F is returned. chosen13 is a target, never a causal input.
    """
    p = schema.integer(port, 1, 2)-1
    f = schema.integer(F)
    if f >= len(game["frame_age"]):
        return None
    d = int(game["delay"][f, p])
    t = f + d
    mask = game["available_mask"][:, p]
    if (t + 1 >= len(mask) or not game["active"][t] or not mask["chosen13"][f]
            or not mask["application_frame"][f] or game["decision_id"][f, p] != f
            or not np.all(game["application_frame"][f, p] == t+1)):
        return None
    window = slice(f+1, t+1)
    if (not mask["applied14"][window].all() or not mask["applied_raw"][window].all()
            or not mask["sent_raw"][f:t].all() or game["reset"][window].any()
            or not np.array_equal(game["frame_age"][f:t+1], np.arange(f, t+1))
            or not np.array_equal(game["applied_raw"][window, p], game["sent_raw"][f:t, p])):
        return None
    items = game["items"][f].copy()
    if p:
        live = items[:, 0] > .5
        items[live, 1] = 1 - items[live, 1]
    return dict(D=d, rows=game["rows"][f, [p, 1-p]].copy(), items=items,
                own_queue14=game["applied14"][window, p].copy(),
                own_queue_raw=game["applied_raw"][window, p].copy(),
                chosen13=game["chosen13"][f, p].copy())


if __name__ == "__main__":
    main()
