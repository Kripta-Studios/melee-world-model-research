"""Standalone Dolphin adapter for the distilled student (CPU only)."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import math
import numpy as np
from research.fox_contact.game.tactical_policy import _x, _y, stage_edge
from research.fox_contact.student.model import ACTIONS, decode_action, feature_vector

def _state(p):
    return {"x":_x(p),"y":_y(p),"percent":float(getattr(p,"percent",0) or 0),
      "hitstun":float(getattr(p,"hitstun_frames_left",0) or 0),"jumps":int(getattr(p,"jumps_left",0) or 0),
      "grounded":bool(getattr(p,"on_ground",False)),"facing":bool(getattr(p,"facing",True))}

class StudentDolphinPolicy:
    def __init__(self, weights: str|Path, port: int, opponent_port: int, device="cpu", threads=1):
        if device != "cpu": raise ValueError("student release is CPU-only")
        self.weights_path = Path(weights)
        self.model = None
        if self.weights_path.suffix == ".npz":
            self.weights = dict(np.load(self.weights_path, allow_pickle=False))
        else:
            import torch
            torch.set_num_threads(int(threads)); self.model=torch.jit.load(str(weights),map_location="cpu").eval()
        self.port,self.opponent_port=port,opponent_port; self.frames=0; self.counts=Counter()
    @property
    def metadata(self): return {"schema":"fox-contact-student-adapter-v1","standalone":True,"device":"cpu"}
    def act(self,gs):
        self.frames+=1
        if self.port not in gs.players or self.opponent_port not in gs.players: self.counts["missing"]+=1; return None
        me,op=_state(gs.players[self.port]),_state(gs.players[self.opponent_port])
        if not all(math.isfinite(v) for v in (me["x"],me["y"],op["x"],op["y"])):
            self.counts["nonfinite"]+=1; return {"main":(.5,.5),"c":(.5,.5),"l":0.,"r":0.,"buttons":[]}
        x=feature_vector(me,op,stage_edge(gs.stage),self.frames)
        if self.model is None:
            w=self.weights; z=(x-w["mean"])/w["scale"]
            z=np.tanh(w["trunk.0.weight"]@z+w["trunk.0.bias"])
            z=np.tanh(w["trunk.2.weight"]@z+w["trunk.2.bias"])
            index=int(np.argmax(w["action.weight"]@z+w["action.bias"]))
        else:
            import torch
            with torch.inference_mode(): logits,_=self.model(torch.from_numpy(x).unsqueeze(0))
            index=int(logits.argmax(1))
        name=ACTIONS[index]; self.counts[name]+=1
        return decode_action(name,toward_right=op["x"]>=me["x"],me_x=me["x"])
    def telemetry(self): return {"schema":"fox-contact-student-metrics-v1","frames":self.frames,"action_counts":dict(self.counts)}

def make_policy(*, selector=None, weights=None, port, opponent_port, device="cpu", threads=1, **_):
    return StudentDolphinPolicy(weights or selector,port,opponent_port,device,threads)
