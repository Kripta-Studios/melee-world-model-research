"""Portable NumPy decision tree with the exact Duelist execution/reflex flow."""
from __future__ import annotations
from pathlib import Path
import json,numpy as np
from melee_llm.state import edge_x
from research.fox_contact.duelist.policy import DuelistPolicy
from research.fox_contact.student.winner import DECISIONS,vec
from research.fox_contact.predicate_student.predicates import transform

class PredicateStudentPolicy(DuelistPolicy):
 def __init__(self,weights,port,opponent_port,style="predicate_student"):
  self.weights_path=Path(weights);self.w=dict(np.load(self.weights_path,allow_pickle=False));super().__init__(port,opponent_port,style)
  self.corrections={int(a):int(b) for a,b in zip(self.w["correction_leaf"],self.w["correction_class"])};self.shadow=None
 def _node(self,x):
  n=0
  while int(self.w["children_left"][n])!=-1:
   n=int(self.w["children_left"][n] if x[int(self.w["feature"][n])]<=self.w["threshold"][n] else self.w["children_right"][n])
  return n
 def decide(self,gs):
  me,op=gs.players[self.port],gs.players[self.opponent_port];raw=vec(me,op,float(edge_x(gs.stage)));x=transform(raw);node=self._node(x)
  c=int(self.w["classes"][int(np.argmax(self.w["value"][node]))]);c=self.corrections.get(node,c)
  return dict(DECISIONS[c])
 def telemetry(self):
  out=super().telemetry();out.update({"schema":"fox-contact-predicate-student-metrics.v1","artifact":self.weights_path.name,"leaf_corrections":len(self.corrections)})
  return out
