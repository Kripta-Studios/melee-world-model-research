"""Per-lane accounting for the raw rows of an eager, paired farm run."""
from __future__ import annotations

import hashlib
import numpy as np
from dwm.registry.records import sha


class Trajectories:
    def __init__(self, lanes, ctx, roles):
        self.ctx=ctx
        self.frames=np.zeros(lanes,dtype=np.int64)
        self.logical=np.zeros(lanes,dtype=np.int64)
        self.commands=[hashlib.sha256() for _ in range(lanes)]
        self.streams=[{} for _ in range(lanes)]
        self.brains=roles
        self.policy=roles["policy"][1]
        if not {"policy","rival"}==set(roles):
            raise ValueError("two independent roles required")
        for role,(seats,brain) in roles.items():
            if sorted(x[0] for x in seats)!=list(range(lanes)):
                raise ValueError("each role requires one seat in every game")
            if getattr(brain,"tape",False):
                if brain.step.tape.role!=role:
                    raise ValueError("incorrect role on the tape")
                for lane in range(lanes):
                    self.streams[lane][role]=hashlib.sha256()
            elif role=="policy":
                raise ValueError("evaluated policy is missing its tape")

    def record(self, players, active):
        for lane in np.flatnonzero(active):
            # The physical order is always port 1, port 2, including BA games.
            self.commands[lane].update(players[lane,:2].tobytes())
        self.frames+=active
        for role,(seats,brain) in self.brains.items():
            if not getattr(brain,"tape",False):
                continue
            step=brain.step
            mask=getattr(brain,"consumed",None)
            if step.uniforms is None:
                if mask is None or any(mask):
                    raise ValueError("missing random numbers on an active decision")
                continue
            draws=np.ascontiguousarray(step.uniforms,dtype="<f8")
            for i,(lane,_) in enumerate(seats):
                if not active[lane] or (mask is not None and not mask[i]):
                    continue
                self.streams[lane][role].update(draws[i].tobytes())
                if role=="policy":
                    self.logical[lane]+=1

    def final(self,lane,percent,wall_s):
        stream={k:h.hexdigest() for k,h in self.streams[lane].items()}
        data=dict(fallback_frames=0,fallback_action="none",wm_fail=0,es_mismatch_frames=0,telemetry={})
        if hasattr(self.policy,"lane_diagnostics"):
            observed=self.policy.lane_diagnostics(int(lane))
            if set(observed)-set(data):
                raise ValueError("unexpected diagnostics")
            data.update(observed)
        data["telemetry"]["rng_roles"]=stream
        return dict(pct_a=float(percent[0]),pct_b=float(percent[1]),wall_s=float(wall_s),
                    logical_frames=int(self.logical[lane]),physical_frames=int(self.frames[lane]),
                    status="ok",attempt_id=self.ctx.attempt_id,rival_delay=self.ctx.rival_delay,
                    exec_mode="sim-tape",rng_sig=sha(stream),traj_hash=self.commands[lane].hexdigest(),**data)
