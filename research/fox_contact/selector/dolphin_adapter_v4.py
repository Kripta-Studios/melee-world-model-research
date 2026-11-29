"""Arena v4: causal one-frame up-smash finisher plus telemetry.

Separate from the frozen v3 BF/P1 process. At sufficiently high rival damage,
close range, and while our Fox is grounded/actionable, v4 pulses C-up for one
frame and forces one neutral release frame. No future state is used.
"""
from __future__ import annotations
import math
from .dolphin_adapter_optimized import ContactDolphinPolicy as _V3Optimized
from .policy_optimized import NeutralOnlySelector


def _neutral():return {"main":(.5,.5),"c":(.5,.5),"l":0.,"r":0.,"buttons":[]}


class ContactDolphinPolicy(_V3Optimized):
    def __init__(self,selector,port,opponent_port,device="cpu",threads=1):
        super().__init__(selector,port,opponent_port,device,threads)
        self.selector=NeutralOnlySelector(selector)
        self._finisher_cooldown=0;self._finisher_release=False;self._v4_last_frame=None
        self.counters.update({"finisher_pulses":0,"finisher_release_frames":0})
        self.metadata.update({"adapter":"ContactDolphinPolicy.v4","behavioral_delta":"neutral-only reranking plus causal high-percent C-up finisher",
                              "finisher":{"min_percent":60.,"max_distance":12.,"cooldown_frames":24}})

    def act(self,gs):
        rollback=self._v4_last_frame is not None and gs.frame<self._v4_last_frame;self._v4_last_frame=gs.frame
        if rollback:self._finisher_cooldown=0;self._finisher_release=False
        proposed=super().act(gs)
        if gs.frame<0 or self.port not in gs.players or self.opp not in gs.players:return proposed
        if self._finisher_cooldown>0:self._finisher_cooldown-=1
        if self._finisher_release:
            self._finisher_release=False;self.counters["finisher_release_frames"]+=1
            self.last_audit={**self.last_audit,"v4_finisher_release":True};return _neutral()
        me,opp=gs.players[self.port],gs.players[self.opp]
        distance=math.hypot(float(opp.position.x-me.position.x),float(opp.position.y-me.position.y))
        actionable=float(getattr(me,"hitstun_frames_left",0))<=0 and float(getattr(me,"hitlag_left",0))<=0
        trigger=(self._finisher_cooldown==0 and actionable and bool(getattr(me,"on_ground",False)) and
                 not bool(getattr(opp,"invulnerable",False)) and float(opp.percent)>=60. and distance<=12.)
        if not trigger:return proposed
        self._finisher_cooldown=24;self._finisher_release=True;self.counters["finisher_pulses"]+=1
        self.last_audit={**self.last_audit,"v4_finisher":True,"v4_opp_percent":float(opp.percent),"v4_distance":distance}
        return {"main":(.5,.5),"c":(.5,1.),"l":0.,"r":0.,"buttons":[]}

    def telemetry(self):
        return {"schema":"fox-contact-telemetry.v1","counters":dict(self.counters),
                "last_audit":dict(self.last_audit),"metadata":dict(self.metadata)}


def make_policy(selector,port,opponent_port,device="cpu",threads=1):
    return ContactDolphinPolicy(selector,port,opponent_port,device,threads)
