"""Thresholded attack residual; all non-attack Duelist behavior stays frozen."""
from __future__ import annotations
from collections import Counter
import math
import numpy as np
from research.fox_contact.duelist.policy import DuelistPolicy
from research.fox_contact.student.winner import DECISIONS
from .train import ATTACK_KEYS, CLASSES

ATTACK_ACTIONS={"uair","usmash","grab","nair"}

def vec(me,op):
    mx,my=float(me.position.x),float(me.position.y);ox,oy=float(op.position.x),float(op.position.y);dx=ox-mx
    speed=lambda p:float((p.speed_ground_x_self if p.on_ground else p.speed_air_x_self)+p.speed_x_attack)
    return np.asarray((mx/80,my/50,ox/80,oy/50,dx/80,(oy-my)/50,math.hypot(dx,oy-my)/100,
      int(me.action.value)/400,int(op.action.value)/400,float(me.action_frame)/60,float(op.action_frame)/60,
      me.on_ground,op.on_ground,bool(me.facing)==(dx>=0),bool(op.facing)==(dx<0),me.off_stage,op.off_stage,
      float(me.percent)/150,float(op.percent)/150,float(me.shield_strength)/60,float(op.shield_strength)/60,
      speed(me)/8,speed(op)/8,float(me.hitstun_frames_left)/60,float(op.hitstun_frames_left)/60,op.invulnerable),np.float32)

class ResidualDuelistPolicy(DuelistPolicy):
    def __init__(self,port,opponent_port,weights):
        super().__init__(port,opponent_port,style="human_attack_residual_v1");self.w=dict(np.load(weights,allow_pickle=False));self.residual=Counter()
    def _logits(self,x):
        w=self.w;z=(x-w["mean"])/w["scale"];z=np.tanh(w["fc1.weight"]@z+w["fc1.bias"]);z=np.tanh(w["fc2.weight"]@z+w["fc2.bias"]);return w["head.weight"]@z+w["head.bias"]
    def decide(self,gs):
        base=super().decide(gs)
        if base["action"] not in ATTACK_ACTIONS:return base
        logits=self._logits(vec(gs.players[self.port],gs.players[self.opponent_port]));q=np.exp(logits-logits.max());q/=q.sum();idx=int(q.argmax());threshold=float(self.w["threshold"])
        if idx==0 or float(q[idx])<threshold:self.residual["abstain"]+=1;return base
        self.residual[f"emit:{CLASSES[idx]}"]+=1;return dict(DECISIONS[ATTACK_KEYS[idx-1]])
    def telemetry(self):
        out=super().telemetry();out["residual_counts"]=dict(self.residual);out["threshold"]=float(self.w["threshold"]);return out

class ConditionalResidualDuelistPolicy(ResidualDuelistPolicy):
    """Choose conversion type only after Duelist has established an attack opportunity."""
    def decide(self,gs):
        base=DuelistPolicy.decide(self,gs)
        if base["action"] not in ATTACK_ACTIONS:return base
        logits=self._logits(vec(gs.players[self.port],gs.players[self.opponent_port]));q=np.exp(logits-logits.max());q/=q.sum();idx=int(q.argmax());threshold=float(self.w["threshold"])
        if float(q[idx])<threshold:self.residual["abstain"]+=1;return base
        self.residual[f"emit:{CLASSES[idx+1]}"]+=1;return dict(DECISIONS[ATTACK_KEYS[idx]])
