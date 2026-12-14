"""DWM worker hooks for R3 04 §3.4 and 06 §9.

FarmObservers receives roles only at setup and on the post-decision boundary.
It owns no actor or environment reference. Present delivers its first stage
through notify() inside act(). Classical choices are copied in pre_step().
One DWM worker has a single generation and a stable set of seats.
"""
from __future__ import annotations

from collections import deque
import gzip
import hashlib
import os
from pathlib import Path

import numpy as np

from dwm.data import simlog, simlog_schema as schema
from dwm.farm.integrity import safe_run_path
from dwm.farm.physical_observer import PhysicalObserver
from dwm.farm.reference import D0Reference
from dwm.farm.telemetry import Telemetry, _reading
from dwm.registry.records import canonical, publication, sha


_GATES = ("ineligible_context", "same_proposal", "nonfinite_confidence",
          "confidence_margin_below_threshold", "greedy_low_confidence")


def _recorder(ctx, configs, ports, delay, pseed):
    c = ctx.cell
    policy, rival = (c["a"], c["b"]) if ctx.policy_side == "a" else (c["b"], c["a"])
    kinds = [policy.partition(":")[0], rival.partition(":")[0]]
    delays = [delay, c["rival_delay"]]
    attempt = schema.integer(ctx.attempt_id, 1, 2)
    if ctx.technical or sha(c) != ctx.cell_id:
        raise ValueError("unsealed SIM recording request")
    root = Path(os.environ["DWM_SIMLOG_DIR"])
    relative = Path(c["exp_id"]) / ctx.cell_id / f"attempt-{attempt}"
    if relative.is_absolute() or len(relative.parts) != 3 or ".." in relative.parts:
        raise ValueError("invalid SIM attempt path")
    metadata = []
    for lane, (cfg, port) in enumerate(zip(configs, ports, strict=True)):
        meta = dict(phase=c["exp_id"], cell_id=ctx.cell_id, attempt_id=attempt,
                    match_seed=c["seed0"] + lane, campaign_seed=c["campaign_seed"],
                    arm=c["arm"], policy_port=port, pseed=schema.integer(pseed), stage=cfg["stage"],
                    policy_spec=policy, policy_sha256=c["module_sha"]["consumer"],
                    module_sha=c["module_sha"], rival_sha256=c["rival_sha"],
                    simulator_sha256=c["sim_binary_sha"], code_rev=c["code_rev"],
                    sim_rev=c["sim_rev"], adapter_rev=c["adapter_rev"], data_sha=c["data_sha"],
                    design_D=c["design_D"], orientation=c["orientation"])
        if kinds[1] in schema.REMOTE:
            rng = c["rng"]
            meta["remote_rng"] = dict(seed=rng["remote_batch_seed"], batch_size=rng["batch"],
                                      order=rng["remote_batch_order"])
        metadata.append(meta)

    def physical(pair):
        return [pair if port == 1 else pair[::-1] for port in ports]

    writer = simlog.SimLog(root / relative, match_configs=configs, delays=physical(delays),
                           kinds=physical(kinds), metadata=metadata,
                           rival_spec=rival, rival_sha=c["rival_sha"])
    return writer, root, relative


def _seats(roles, n):
    if set(roles) != {"policy", "rival"}:
        raise ValueError("two physical roles required")
    seats = {}
    for key, (pairs, _) in roles.items():
        seats[key] = tuple((schema.integer(l, 0, n-1), schema.integer(p, 1, 2)) for l, p in pairs)
        if sorted(l for l, _ in seats[key]) != list(range(n)):
            raise ValueError("one seat per role and lane required")
    if set(seats["policy"]) & set(seats["rival"]):
        raise ValueError("two physical ports required")
    return seats


class FarmObservers:
    """Wire once after admission. Call reset, then pre/post on every physical step.

    final(lane, row) enriches the result *after* Trajectories.final and before
    serialization. close() is called only on success, never in a finally block.
    """

    def __init__(self, ctx, roles, match_configs):
        c = ctx.cell
        self._n = n = schema.integer(c["lanes"], 1)
        self._seats = _seats(roles, n)
        ordered = dict(self._seats["policy"])
        self._ports = tuple(ordered[i] for i in range(n))
        self._seeds = tuple(range(c["seed0"], c["seed0"] + n))
        configs = schema.portable(match_configs)
        if (c["games"] != n or tuple(cfg["seed"] for cfg in configs) != self._seeds
                or any(p != (1+i%2 if ctx.policy_side == "a" else 2-i%2)
                       for i, p in enumerate(self._ports))):
            raise ValueError("unexpected match assignment or orientation")
        bot = roles["policy"][1]
        self._present = c[ctx.policy_side].startswith("present:")
        self._delay = schema.integer(c["delay_D"], 0, 18)
        if c["arm"] == "E-full":
            self._delay = 0
        actual = bot.observation_delay if self._present else bot.delay
        if actual != self._delay or getattr(bot, "warmup", 0):
            raise ValueError("incorrect effective observation or emission delay")
        rival = roles["rival"][1]
        self._local_rival = c["b" if ctx.policy_side == "a" else "a"].partition(":")[0] in schema.LOCAL
        self._out = None if ctx.technical else safe_run_path(ctx.out)
        self._tele = self._reference = self._physical = self._log = None
        self._gates = None
        if c["telemetry"]:
            self._tele = Telemetry(c["campaign_seed"], self._seeds)
            self._sampled = tuple(self._tele.summary(i)["sampled"] for i in range(n))
            # Advanced indexing copies only selected physical rows. The
            # reference pads unused positions with the first selected seat.
            filler = next((lane for lane, _ in self._seats["policy"] if self._sampled[lane]), 0)
            self._read = np.where(self._sampled, np.arange(n), filler)
            self._reference = D0Reference(c["campaign_seed"], self._seeds, self._seats["policy"],
                                          self._sampled, delay=self._delay, temperature=bot.step.temperature)
            self._physical = PhysicalObserver(self._ports)
            self._pending = [deque() for _ in range(n)]
            self._agreements = [bytearray() for _ in range(n)]
            self._gates = [{} for _ in range(n)] if bot.neutral2 else None
        if c["simlog"]:
            self._log, self._root, self._relative = _recorder(ctx, configs, self._ports, self._delay, bot.pseed)
            bot.simlog = self._log
            if self._local_rival:
                rival.simlog = self._log
        if self._present:
            observers = tuple(x for x in (self._tele, self._log) if x is not None)
            bot.observers = (*bot.observers, *observers)
        self._t = 0
        self._active = None
        self._ended = np.zeros(n, np.int64)
        self._finished = {}
        self._stepping = self._closed = False

    def reset(self, state):
        if self._active is not None or len(state) != self._n:
            raise ValueError("expected one initial reset")
        self._active = np.ones(self._n, bool)
        if self._log is not None:
            self._log.reset(state.copy())
        if self._physical is not None:
            self._physical.reset(state.copy())

    def _classic(self, bot):
        """Retain F until its scheduled physical emission. Discard the unsent tail."""
        from farm.present import CausalSeat, FrozenDecision, OracleBatch

        seats, presented, truth, packed = [], [], [], []
        for i, (lane, port) in enumerate(self._seats["policy"]):
            if not self._active[lane]:
                continue
            if not bot.consumed[i] or bot.step.logical_frame[i] != self._t:
                raise ValueError("missing classical decision")
            current = _reading(bot.last_read[i]) if self._sampled[lane] else None
            queue = self._pending[lane]
            queue.append((self._t, current, bot.queued[i, -1].copy()))
            if len(queue) <= self._delay:
                continue
            f, previous, choice = queue.popleft()
            if f + self._delay != self._t or not np.array_equal(choice, bot.queued[i, 0]):
                raise ValueError("classical choice and emitted queue head disagree")
            seats.append(CausalSeat(lane, port, 1, f, self._t))
            presented.append(previous)
            truth.append(current)
            packed.append(choice)
        if not seats:
            return None
        pads, fallback = np.stack(packed), np.zeros(len(seats), bool)
        pads.flags.writeable = fallback.flags.writeable = False
        # A classical actor has no predictor. Its predictor-only metrics are
        # omitted from frame detail and explicitly unavailable in the summary.
        decision = FrozenDecision(tuple(seats), tuple(presented), pads, fallback, 0.)
        self._tele.observe(decision, OracleBatch([], truth, np.empty((0,)), []))
        return decision

    def _compare(self, frame, bot):
        from farm.common import Frame

        decision = bot.decision if self._present else self._classic(bot)
        if self._gates is not None:
            for lane in np.flatnonzero(self._active).tolist():
                self._gates[lane] = dict(bot.gate_by_lane.get(lane, {}))
        if not np.any(self._active & self._sampled):
            return
        copy = Frame(frame.obs[self._read], frame.inputs[self._read], frame.has_input.copy(),
                     frame.fresh.copy(), frame.active.copy())
        refs = self._reference.observe(copy)
        expected = set()
        if decision is not None:
            for seat, pad in zip(decision.seats, decision.chosen13, strict=True):
                lane = seat.lane
                if (not self._active[lane] or seat.port != self._ports[lane] or seat.generation != 1
                        or seat.physical_frame != self._t or seat.logical_frame != self._t - self._delay):
                    raise ValueError("unexpected telemetry seat or clock")
                if not self._sampled[lane]:
                    continue
                expected.add(lane)
                if lane not in refs or refs[lane][0] != seat.logical_frame:
                    raise ValueError("missing or misaligned same-tape reference")
                f, reference = refs[lane]
                self._tele.supplement(lane, f, reference13=reference)
                self._agreements[lane].append(int(np.array_equal(pad, reference)))
        if set(refs) != expected:
            raise ValueError("unexpected same-tape reference")

    def pre_step(self, frame, roles, raw):
        """After all act/collect calls and assembly, immediately before env.step."""
        if (self._active is None or self._stepping or self._closed or not self._active.any()
                or not np.array_equal(frame.active, self._active)):
            raise ValueError("unexpected observer pre_step")
        bot = roles["policy"][1]
        if self._tele is not None:
            self._compare(frame, bot)
        if self._log is not None:
            if not self._present:
                self._log.choose(self._seats["policy"], bot.queued[:, -1].copy())
            if self._local_rival:
                self._log.choose(self._seats["rival"], roles["rival"][1].queued[:, -1].copy())
            self._log.pre_step(raw.copy())
        self._stepping = True

    def post_step(self, state, applied, done):
        """Include the terminal observation, before retirement or cursor reset."""
        if (not self._stepping or done.shape != (self._n,) or done.dtype != np.bool_
                or np.any(done & ~self._active)):
            raise ValueError("unexpected observer post_step")
        if self._log is not None:
            self._log.post_step(state.copy(), applied.copy(), done.copy())
        if self._physical is not None:
            self._physical.post_step(state.copy(), self._active.copy(), done.copy())
        self._t += 1
        self._ended[done] = self._t
        self._active[done] = False
        self._stepping = False

    def _detail(self, lane):
        """One detached sampled game at a time, never inside the SIM archive."""
        frames = self._tele.frames(lane)
        for item, same in zip(frames, self._agreements[lane], strict=True):
            item["cmd_agree_d0"] = bool(same)
            if not self._present:
                for key in ("wm_ms", "anim_match_self", "anim_match_opp", "pos_sqerr_self", "pos_sqerr_opp"):
                    del item[key]
        document = dict(schema="dwm-telemetry/1", regenerable=True, seed=self._seeds[lane],
                        lane=lane, policy_port=self._ports[lane], delay=self._delay, frames=frames)
        payload = gzip.compress(canonical(document), compresslevel=1, mtime=0)
        name = f"telemetry-{lane}.json.gz"
        publication(safe_run_path(self._out / name), payload)
        return dict(file=name, frames=len(frames), bytes=len(payload), regenerable=True,
                    sha256=hashlib.sha256(payload).hexdigest())

    def _summary(self, lane, row):
        info = self._tele.summary(lane)
        physical = self._physical.summary(lane)
        n = row["physical_frames"]
        emissions = max(n - self._delay, 0)
        sampled = emissions if self._sampled[lane] else 0
        if (info["observed_frames"] != emissions or info["sampled_frames"] != sampled
                or info["cmd_reference_frames"] != sampled or len(self._agreements[lane]) != sampled
                or info["fallback_frames"] != row["fallback_frames"]
                or physical["recovery_frames"] != n):
            raise ValueError("observer coverage differs from the completed game")
        # Recovery uses physical transitions, including the terminal transition.
        missing = info["unavailable"]
        for key in ("sd_count", "recoveries_ok", "recoveries_fail"):
            missing.pop(key, None)
        missing.update(physical.pop("unavailable"))
        info.update(physical)
        if not self._present:
            for key in ("anim_acc_self", "anim_acc_opp", "pos_rmse_self", "pos_rmse_opp",
                        "wm_ms_p50", "wm_ms_p99"):
                info[key], missing[key] = None, "no_present_predictor"
            tail = len(self._pending[lane])
            if tail != n - emissions:
                raise ValueError("incorrect classical censoring")
            info["unemitted_decisions"] = tail
            self._pending[lane].clear()
        if self._gates is not None:
            counts = self._gates[lane]
            if (set(counts) - set(_GATES) or sum(counts.values()) != row["logical_frames"]
                    or any(type(value) is not int or value < 0 for value in counts.values())):
                raise ValueError("incomplete or unknown neutral2 gate reasons")
            info.update({"gate_"+reason: counts.get(reason, 0) for reason in _GATES})
            info["gate_total"] = sum(counts.values())
        if self._out is not None and self._sampled[lane]:
            info["detail"] = self._detail(lane)
        return info

    def final(self, lane, row):
        """Enrich this one result in place. Keep existing RNG and reliability data."""
        lane = schema.integer(lane, 0, self._n-1)
        n = int(self._ended[lane])
        logical = max(n-self._delay, 0) if self._present else n
        if (self._closed or self._stepping or not n or lane in self._finished
                or row["seed"] != self._seeds[lane] or row["physical_frames"] != n
                or row["logical_frames"] != logical):
            raise ValueError("incorrect observer finalization")
        digest = schema.digest(row["traj_hash"])
        if self._tele is not None:
            info = self._summary(lane, row)
            if info.keys() & row["telemetry"].keys():
                raise ValueError("observer would overwrite a policy diagnostic")
            row["telemetry"].update(info)
        self._finished[lane] = (row["seed"], n+1, digest)

    def close(self):
        """Cross-check the sealed SIM inventory against the independent raw stream."""
        if (self._closed or self._stepping or len(self._finished) != self._n
                or self._active is None or self._active.any()):
            raise ValueError("missing terminal observer rows or repeated closure")
        report = dict(reference=self._reference.report() if self._reference is not None else None,
                      simlog=None)
        if self._log is not None:
            self._log.close()
            doc = simlog.read_manifest(self._root / self._relative)
            games = doc["games"]
            actual = {g["lane"]: (g["match_config"]["seed"], g["frames"], g["traj_hash"]) for g in games}
            if (len(games) != self._n or any(g["generation"] != 1 for g in games)
                    or self._finished != actual):
                raise ValueError("SIM manifest and worker trajectories disagree")
            report["simlog"] = dict(manifest=(self._relative / "manifest.json").as_posix(),
                                    sha256=sha(doc), games=self._n)
        self._closed = True
        return report
