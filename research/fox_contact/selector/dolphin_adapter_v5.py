"""Arena v5: state-aware causal finisher macro and neutral-only reranking."""
from __future__ import annotations
import math
from .dolphin_adapter_optimized import ContactDolphinPolicy as _Executor
from .policy_optimized import NeutralOnlySelector


def _ctrl(main=(.5,.5),c=(.5,.5),buttons=()):
    return {"main":tuple(map(float,main)),"c":tuple(map(float,c)),"l":0.,"r":0.,"buttons":list(buttons)}


class ContactDolphinPolicy(_Executor):
    """V5 differs from its matched prior only through candidate selection."""
    def __init__(self,selector,port,opponent_port,device="cpu",threads=1):
        super().__init__(selector,port,opponent_port,device,threads);self.selector=NeutralOnlySelector(selector)
        self._macro=[];self._macro_kind=None;self._cooldown=0;self._v5_last_frame=None
        self.counters.update({"finisher_triggers":0,"finisher_frames":0,"finisher_completed":0,"finisher_aborted":0,
                              "finisher_up_smash":0,"finisher_forward_smash":0,"finisher_jump_up_air":0,"finisher_air_up":0})
        self.metadata.update({"adapter":"ContactDolphinPolicy.v5","behavioral_delta":"state-aware causal finisher macro",
                              "finisher":{"min_percent":55.,"max_distance":18.,"cooldown_frames":30}})

    @staticmethod
    def _actionable(p):
        return float(getattr(p,"hitstun_frames_left",0))<=0 and float(getattr(p,"hitlag_left",0))<=0

    def _make_macro(self,gs):
        me,opp=gs.players[self.port],gs.players[self.opp];dx=float(opp.position.x-me.position.x);dy=float(opp.position.y-me.position.y)
        dist=math.hypot(dx,dy)
        if self._cooldown or not self._actionable(me) or bool(getattr(opp,"invulnerable",False)) or float(opp.percent)<55 or dist>18:return None
        toward=.88 if dx>0 else .12;ctoward=1. if dx>0 else 0.
        if bool(getattr(me,"on_ground",False)):
            if dy>4 and bool(getattr(opp,"off_stage",False) or not getattr(opp,"on_ground",True)):
                return "jump_up_air",[_ctrl((toward,.78),buttons=("BUTTON_X",)),_ctrl((toward,.72)),_ctrl((toward,.66),(.5,1.)),_ctrl()]
            edgeward=abs(float(opp.position.x))>55 and abs(dx)>5
            return (("forward_smash",[_ctrl((.5,.5),(ctoward,.5)),_ctrl()]) if edgeward
                    else ("up_smash",[_ctrl((.5,.5),(.5,1.)),_ctrl()]))
        if dy>1:return "air_up",[_ctrl((toward,.62),(.5,1.)),_ctrl((toward,.58)),_ctrl()]
        return None

    def act(self,gs):
        rollback=self._v5_last_frame is not None and gs.frame<self._v5_last_frame;self._v5_last_frame=gs.frame
        if rollback:self._macro=[];self._macro_kind=None;self._cooldown=0
        proposed=super().act(gs)
        if gs.frame<0 or self.port not in gs.players or self.opp not in gs.players:return proposed
        if self._cooldown:self._cooldown-=1
        if self._macro and not self._actionable(gs.players[self.port]):
            self._macro=[];self._macro_kind=None;self.counters["finisher_aborted"]+=1;return proposed
        if not self._macro:
            made=self._make_macro(gs)
            if made:
                self._macro_kind,self._macro=made;self._cooldown=30;self.counters["finisher_triggers"]+=1
                self.counters["finisher_"+self._macro_kind]+=1
                self.last_audit={**self.last_audit,"v5_finisher":self._macro_kind,
                                 "v5_opp_percent":float(gs.players[self.opp].percent)}
        if not self._macro:return proposed
        out=self._macro.pop(0);self.counters["finisher_frames"]+=1
        if not self._macro:self.counters["finisher_completed"]+=1;self._macro_kind=None
        return out

    def telemetry(self):
        return {"schema":"fox-contact-telemetry.v1","counters":dict(self.counters),
                "last_audit":dict(self.last_audit),"metadata":dict(self.metadata)}


def make_policy(selector,port,opponent_port,device="cpu",threads=1):
    return ContactDolphinPolicy(selector,port,opponent_port,device,threads)
