import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location("firsthit",Path(__file__).with_name("run.py")); M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
S=np.dtype([("stocks","u1"),("percent","f4")])
def slots(a,b):
    x=np.zeros(2,S); x["stocks"]=4; x[0]["percent"]=a; x[1]["percent"]=b; return x
def test_outcomes_are_exhaustive():
    root=slots(0,0)
    assert M.classify(root,[slots(0,3)])[0]=="own_first"
    assert M.classify(root,[slots(2,0)])[0]=="received_first"
    assert M.classify(root,[slots(2,3)])[0]=="tie"
    assert M.classify(root,[slots(0,0)])[0]=="no_event"
def test_tie_break_prefers_prior_then_heads():
    cs=[{"logp":-2.,"heads":[0,0,0,0]},{"logp":-1.,"heads":[1,1,1,1]}]
    assert M.pick(cs,lambda c:0)==1
