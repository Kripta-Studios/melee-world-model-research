"""Feature/action ABI for the student of the CPU9-winning Duelist policy."""
from __future__ import annotations
import json, math
import numpy as np

BASE_FEATURES=("mx","my","ox","oy","dx","dy","gap","me_action","opp_action","me_frame","opp_frame",
 "me_ground","opp_ground","me_facing_toward","opp_facing_toward","me_off","opp_off","me_pct","opp_pct",
 "me_shield","opp_shield","me_vx","opp_vx","me_hitstun","opp_hitstun","opp_invuln",
 "edge","me_edge_margin","opp_edge_margin","me_actionable","opp_hitstun_flag","me_shielding","opp_shielding",
 "me_aerial_action","me_dead","opp_grab_action","opp_throw_action","opp_phase_startup","opp_phase_active","opp_phase_endlag")
FEATURES=BASE_FEATURES+tuple(f"me_action_{i}" for i in range(398))+tuple(f"opp_action_{i}" for i in range(398))
DECISIONS=(
 {"action":"recover"},{"action":"laser","jump":"none","count":1},
 {"action":"approach","frames":7},{"action":"approach","frames":9},
 {"action":"dash_dance","frames":8},{"action":"dash_dance","frames":10},
 {"action":"drop_platform"},{"action":"shield","frames":12},{"action":"wait","frames":2},
 {"action":"uair","jump":"full","dir":"toward","fastfall":False},
 {"action":"usmash","dir":"toward"},{"action":"grab","throw":"u","dir":"toward"},
 {"action":"nair","jump":"short","dir":"toward","fastfall":True},
 {"action":"nair","jump":"none","dir":"toward","fastfall":True},)
DECISIONS=DECISIONS+(
 {"action":"ledge","ledge":"getup"},
 {"action":"shine","then":"jump","dir":"toward"},)
KEYS=tuple(json.dumps(x,sort_keys=True) for x in DECISIONS)

def vec(me,op,edge=68.):
 from melee import Action as A
 from melee_llm.state import AERIALS,DEAD,SHIELDING,actionable,attack_phase,in_hitstun
 mx,my=float(me.position.x),float(me.position.y); ox,oy=float(op.position.x),float(op.position.y); dx=ox-mx
 speed=lambda p: float((p.speed_ground_x_self if p.on_ground else p.speed_air_x_self)+p.speed_x_attack)
 v=(mx/80,my/50,ox/80,oy/50,dx/80,(oy-my)/50,math.hypot(dx,oy-my)/100,
   int(me.action.value)/400,int(op.action.value)/400,float(me.action_frame)/60,float(op.action_frame)/60,
   me.on_ground,op.on_ground,bool(me.facing)==(dx>=0),bool(op.facing)==(dx<0),me.off_stage,op.off_stage,
   float(me.percent)/150,float(op.percent)/150,float(me.shield_strength)/60,float(op.shield_strength)/60,
   speed(me)/8,speed(op)/8,float(me.hitstun_frames_left)/60,float(op.hitstun_frames_left)/60,op.invulnerable,
   edge/90,(edge-abs(mx))/40,(edge-abs(ox))/40,actionable(me),in_hitstun(op),me.action in SHIELDING,op.action in SHIELDING,
   me.action in AERIALS,me.action in DEAD,op.action in {A.GRAB,A.GRAB_RUNNING,A.GRAB_PULLING,A.GRAB_RUNNING_PULLING,A.GRAB_WAIT},
   op.action in {A.THROW_FORWARD,A.THROW_BACK,A.THROW_UP,A.THROW_DOWN},attack_phase(op)=="startup",attack_phase(op)=="ACTIVE",attack_phase(op)=="endlag")
 a=np.zeros(len(FEATURES),np.float32); a[:len(BASE_FEATURES)]=v
 a[len(BASE_FEATURES)+int(me.action.value)]=1
 a[len(BASE_FEATURES)+398+int(op.action.value)]=1
 if not np.isfinite(a).all(): raise ValueError("nonfinite")
 return a

def numpy_logits(weights,x):
 z=(x-weights["mean"])/weights["scale"]
 z=np.tanh(weights["fc1.weight"]@z+weights["fc1.bias"])
 z=np.tanh(weights["fc2.weight"]@z+weights["fc2.bias"])
 return weights["head.weight"]@z+weights["head.bias"]

def tree_predict(weights,x):
 node=0
 while int(weights["children_left"][node]) != -1:
  node=int(weights["children_left"][node] if x[int(weights["feature"][node])] <= weights["threshold"][node] else weights["children_right"][node])
 return int(weights["classes"][int(np.argmax(weights["value"][node]))])
