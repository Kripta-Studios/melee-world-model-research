from pathlib import Path
from types import SimpleNamespace
import melee
from research.fox_contact.duelist.policy_v4 import ContactDuelistPolicy
from research.fox_contact.duelist.test_policy_v4 import p
from research.fox_contact.predicate_student.policy import PredicateStudentPolicy
HERE=Path(__file__).resolve().parent
def choose(me,opp):
 gs=SimpleNamespace(players={1:me,2:opp},stage=melee.Stage.FINAL_DESTINATION)
 return ContactDuelistPolicy(1,2).decide(gs),PredicateStudentPolicy(HERE/"predicate_student.npz",1,2).decide(gs)
def test_exact_contact_fixtures():
 for gap,action in ((5,"shine"),(12,"usmash"),(24,"nair"),(50,"laser")):
  teacher,student=choose(p(0),p(gap,facing=False));assert teacher==student,(gap,teacher,student);assert student["action"]==action
def test_ledge_guard_and_recovery():
 ledge=p(-88,action=melee.Action.EDGE_HANGING,ground=False);teacher,student=choose(ledge,p(0,facing=False));assert teacher==student=={"action":"ledge","ledge":"getup"}
 off=p(-95,ground=False);off.off_stage=True;teacher,student=choose(off,p(0,facing=False));assert teacher==student=={"action":"recover"}
