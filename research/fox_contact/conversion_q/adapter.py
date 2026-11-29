"""Deploy conversion-Q on top of frozen Approach-Q/Counter-v3."""
import json
from pathlib import Path
import numpy as np
from melee_llm.state import attack_phase, in_hitstun
from research.fox_contact.approach_q.adapter import ApproachQPolicy
from research.fox_contact.duelist.policy import _xy

class ConversionQPolicy(ApproachQPolicy):
    def __init__(self,port,opponent_port,approach_model_path,conversion_model_path):
        super().__init__(port,opponent_port,approach_model_path)
        m=json.loads(Path(conversion_model_path).read_text())
        self.conversion_weights={k:np.asarray(v,float) for k,v in m["weights"].items()}
        self.conversion_counts={k:0 for k in self.conversion_weights}

    def decide(self,gs):
        base=super().decide(gs); me,opp=gs.players[self.port],gs.players[self.opponent_port]
        mx,my=_xy(me); ox,oy=_xy(opp); gap=abs(ox-mx); pct=float(opp.percent); edge=abs(ox)
        vulnerable=in_hitstun(opp) or attack_phase(opp)=="endlag" or pct>=55 or edge>=37
        if me.off_stage or gap>20 or not vulnerable: return base
        x=np.asarray((1.,np.clip((pct-55)/80,-1,1),np.clip((edge-30)/30,-1,1),np.clip((oy-my)/25,-1,1)))
        arm=max(self.conversion_weights,key=lambda a:float(self.conversion_weights[a]@x)); self.conversion_counts[arm]+=1
        if arm=="usmash": return {"action":"usmash","dir":"toward"}
        if arm=="shine": return {"action":"shine","then":"jump","dir":"toward"}
        if arm=="bair": return {"action":"bair","jump":"short","dir":"away","fastfall":True}
        if arm=="uair": return {"action":"uair","jump":"full","dir":"toward","fastfall":False}
        return {"action":"bair","jump":"short","dir":"away","fastfall":False}

    def telemetry(self):
        out=super().telemetry(); out["conversion_q"]=dict(sorted(self.conversion_counts.items())); return out
