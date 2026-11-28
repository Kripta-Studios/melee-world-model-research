"""Isolated recovery selector for Faynt; does not modify the risk1 runner."""
from __future__ import annotations
import atexit, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RECOVERY = ROOT / "research" / "fox_recovery"
if str(RECOVERY) not in sys.path:
    sys.path.insert(0, str(RECOVERY))
from selector import RecoverySelector

MODE = "recovery"

def requested(spec):
    options = spec.partition(":")[2].split(",")[1:]
    parsed = dict(x.split("=",1) for x in options if "=" in x)
    mode = parsed.get("tactical")
    if mode not in (None, MODE): raise ValueError(f"unsupported recovery runner mode: {mode}")
    return mode == MODE

def _write(brain):
    target=os.environ.get("FARM_RECOVERY_METRICS")
    if target and getattr(brain,"recovery_enabled",False):
        p=Path(target);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps({"schema":"faynt_recovery_metrics.v1","mode":MODE,
          "policy_mask":["main_stick.x"],"other_proposal_policy":"abstain",**brain.recovery_selector.report()},indent=2,sort_keys=True)+"\n")

def install():
    from farm import faynt
    if getattr(faynt.FayntBrain,"_recovery_override",False): return
    original_init, original_decide, original_report = faynt.FayntBrain.__init__, faynt.FayntBrain.decide, faynt.FayntBrain.report
    def init(self,spec,seats,seed=0,check=False,graph=True):
        original_init(self,spec,seats,seed,check,graph)
        self.recovery_enabled=requested(spec)
        self.recovery_selector=RecoverySelector() if self.recovery_enabled else None
        if self.recovery_enabled: atexit.register(_write,self)
    def decide(self,states,frame):
        if not self.recovery_enabled: return original_decide(self,states,frame)
        reset=np.zeros(len(self.seats),bool);active=np.zeros(len(self.seats),bool)
        for i,(lane,port) in enumerate(self.seats):
            if lane not in states: continue
            active[i]=True
            if frame.fresh[lane] or self.parsers[i] is None:
                self.parsers[i],reset[i]=self.reader(port),True;self.recovery_selector.reset(lane)
            game=self.parsers[i](states[lane])
            if self.own:
                game=game._replace(p0=game.p0._replace(controller=faynt.controller_of(faynt.NEUTRAL if reset[i] else self.queued[i,-1])))
            self.last_read[i]=game
        actions=np.asarray(self.step(self.last_read,reset)).copy()
        for i in np.flatnonzero(active):
            actions[i]=self.recovery_selector(self.last_read[i],actions[i],stream_id=self.seats[i][0])
        self.queued[reset]=faynt.NEUTRAL
        self.queued=np.concatenate([self.queued[:,1:],actions[:,None]],axis=1)
        for i,(lane,_) in enumerate(self.seats):
            if lane in states: faynt.press(self.controllers[i],self.queued[i,0])
    def report(self):
        base=original_report(self)
        return base if not self.recovery_enabled else {"tactical":MODE,"metrics":self.recovery_selector.report(),"upstream":base}
    faynt.FayntBrain.__init__,faynt.FayntBrain.decide,faynt.FayntBrain.report=init,decide,report
    faynt.FayntBrain._recovery_override=True
