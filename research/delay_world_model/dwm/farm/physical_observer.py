"""Physical recovery outcomes for the policy port, independent of policy delay.

Online version of research/fox_contact/game/recovery_audit.py::recoveries.
Use libmelee ground edges for all six arena stages. No event parser, decision,
or action history is needed. The native player and terminal records do not
attribute KOs, so a stock loss cannot supply a self-destruct label.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np


def _edges():
    from melee import stages
    from melee_llm.sim.state import SIM_STAGE

    edges = {sid: float(stages.EDGE_GROUND_POSITION[name]) for name, sid in SIM_STAGE.items()}
    if set(edges) != {2, 3, 8, 28, 31, 32} or not all(
            math.isfinite(x) and x > 0 for x in edges.values()):
        raise ValueError("invalid arena stage geometry")
    return edges


@dataclass(slots=True)
class _Game:
    stage: int
    edge: float
    frame: int
    stocks: int
    grounded: bool
    outside_x: float
    frames: int = 0
    eligible: int = 0
    pending: bool = False
    done: bool = False
    ok: int = 0
    fail: int = 0

    def advance(self, frame, stocks, eligible, standing, outside, terminal):
        lost = stocks < self.stocks
        if self.pending and (lost or standing):
            self.fail += int(lost)
            self.ok += int(not lost)
            self.pending = False
        if lost:
            self.grounded = False
        elif standing:
            self.grounded = True
        elif self.grounded and outside:
            self.pending = True
            self.grounded = False
        self.stocks, self.frame, self.done = stocks, frame, terminal
        self.frames += 1
        self.eligible += int(eligible)


def _point(row, port, edge, outside_x):
    # A fighter may be asleep at stock loss. The source and stocks still
    # apply, even when present is false. Ignore follower and unused slots.
    mine = [s for s in row["slots"] if int(s["source_player"]) == port - 1]
    if len(mine) != 1:
        raise ValueError("missing or duplicate SIM policy slot")
    slot = mine[0]
    x, y = abs(float(slot["pos_x"])), float(slot["pos_y"])
    ground = int(slot["on_ground"])
    if not math.isfinite(x) or not math.isfinite(y) or ground not in (0, 1):
        raise ValueError("invalid physical recovery state")
    eligible = int(slot["action_id"]) > 13
    standing = eligible and bool(ground) and x <= edge and y >= -1
    outside = eligible and (x > outside_x or y < -5)
    return int(row["frame_id"]), int(slot["stocks"]), eligible, standing, outside


class PhysicalObserver:
    """Observe every SIM transition for one game per lane, including terminal.

    Pass one-based physical policy ports. reset() sees the initial observation
    before the first step. post_step() receives the same active mask used by
    the simulator, before retiring done lanes. Only scalars survive a call.
    """

    def __init__(self, policy_ports):
        ports = tuple(policy_ports)
        if not ports or any(isinstance(p, bool) or not isinstance(p, Integral)
                            or p not in (1, 2) for p in ports):
            raise ValueError("expected physical policy ports 1 or 2")
        self._ports = tuple(map(int, ports))
        self._edges = _edges()
        self._games = []

    def reset(self, obs):
        if any(not game.done for game in self._games):
            raise ValueError("reset during an unfinished game")
        if np.shape(obs) != (len(self._ports),):
            raise ValueError("misaligned SIM reset")
        games = []
        for row, port in zip(obs, self._ports):
            stage = int(row["stage_id"])
            if stage not in self._edges:
                raise ValueError("unknown SIM stage")
            # Match the float32 position comparisons in the replay audit.
            raw = self._edges[stage]
            edge, outside_x = float(np.float32(raw)), float(np.float32(raw + 2))
            frame, stocks, _, standing, _ = _point(row, port, edge, outside_x)
            games.append(_Game(stage, edge, frame, stocks, standing, outside_x))
        self._games = games

    def post_step(self, state, active, done):
        if not self._games:
            raise ValueError("physical observer needs reset")
        shape = (len(self._games),)
        active, done = np.asarray(active), np.asarray(done)
        if np.shape(state) != shape or any(
                mask.shape != shape or mask.dtype != np.bool_ for mask in (active, done)):
            raise ValueError("misaligned SIM state or masks")
        updates = []
        for i, game in enumerate(self._games):
            if active[i] == game.done or (done[i] and not active[i]):
                raise ValueError("inconsistent active or terminal lane")
            if not active[i]:
                continue
            row = state[i]
            if int(row["stage_id"]) != game.stage or int(row["frame_id"]) != game.frame + 1:
                raise ValueError("stage changed or physical frames skipped")
            point = _point(row, self._ports[i], game.edge, game.outside_x)
            updates.append((game, point, bool(done[i])))
        # A malformed lane cannot cause partial accounting in the others.
        for game, point, terminal in updates:
            game.advance(*point, terminal)

    def summary(self, lane):
        """Coverage counts transitions. Only recovery_observations includes reset.

        A trailing attempt is censored at terminal, pending before terminal.
        The recovery success denominator is recovery_resolved, never attempts.
        """
        if (isinstance(lane, bool) or not isinstance(lane, Integral)
                or not 0 <= lane < len(self._games)):
            raise ValueError("unknown physical lane")
        g = self._games[lane]
        resolved = g.ok + g.fail
        unavailable = {"sd_count": "sim_missing_ko_attribution"}
        if not g.frames:
            unavailable.update(recoveries_ok="no_transitions", recoveries_fail="no_transitions")
        return dict(sd_count=None, sd_frames=0, unavailable=unavailable,
                    recovery_protocol="fox_contact/recovery_audit/1",
                    recovery_stage_id=g.stage, recovery_edge=self._edges[g.stage],
                    recovery_frames=g.frames, recovery_observations=g.frames + 1,
                    recovery_eligible_frames=g.eligible, recovery_resolved=resolved,
                    recovery_attempts=resolved + int(g.pending),
                    recoveries_pending=int(g.pending and not g.done),
                    recoveries_censored=int(g.pending and g.done),
                    recoveries_ok=g.ok if g.frames else None,
                    recoveries_fail=g.fail if g.frames else None)
