"""NumPy-only standalone agent distilled from winning Duelist decisions."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import numpy as np
from melee_llm.state import SHIELDING,edge_x
from research.fox_contact.student.recovery_executor import StudentRecoveryExecutor
from research.fox_contact.student.winner import DECISIONS,numpy_logits,tree_predict,vec
class WinnerStudentPolicy:
 def __init__(self,weights,port,opponent_port):
  self.w=dict(np.load(Path(weights),allow_pickle=False));self.port=port;self.opponent_port=opponent_port;self.executor=None;self.frames=0;self.decisions=Counter()
 def setup(self,controller): self.executor=StudentRecoveryExecutor(controller,self.port,self.opponent_port,reflexes=True)
 def decide(self,gs):
  me,op=gs.players[self.port],gs.players[self.opponent_port];x=vec(me,op,float(edge_x(gs.stage)))
  index=tree_predict(self.w,x) if "children_left" in self.w else int(np.argmax(numpy_logits(self.w,x)))
  return dict(DECISIONS[index])
 def step(self,gs):
  if self.executor is None: raise RuntimeError("setup required")
  self.frames+=1
  for _ in self.executor.drain(): pass
  me=gs.players[self.port];d=self.decide(gs); reflex=bool(self.executor.cur and self.executor.cur.reflex); current=self.executor.cur.name if self.executor.cur else None
  urgent=(not reflex and d["action"]=="recover") or (me.action in SHIELDING and d["action"]=="grab")
  if (not reflex and self.executor.idle) or (urgent and current!=d["action"]) or (self.executor.interruptible and d["action"] not in (current,"approach","dash_dance")):
   self.decisions[self.executor.start(d)]+=1
  self.executor.step(gs)
 def telemetry(self): return {"schema":"fox-contact-winning-student-metrics-v2","frames":self.frames,"decisions":dict(self.decisions),"recovery":self.executor.recovery_telemetry() if self.executor else None}
