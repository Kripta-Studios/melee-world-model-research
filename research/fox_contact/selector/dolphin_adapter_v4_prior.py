"""Matched v4 executor control: candidate-zero prior, same finisher and fallbacks."""
from __future__ import annotations
from .dolphin_adapter_v4 import ContactDolphinPolicy as _SelectorV4


class PriorOnly:
    def __init__(self,delegate):self.metadata=dict(delegate.metadata)
    def select(self,history,candidates,sequences,stage):
        return 0,{"selected":0,"proposed":0,"changed":False,"arm":"bc_prior_control",
                  "candidate_logp":[float(c.logp) for c in candidates],"neutral_gate":True,"thread_limit":1}


class ContactDolphinPolicy(_SelectorV4):
    def __init__(self,selector,port,opponent_port,device="cpu",threads=1):
        super().__init__(selector,port,opponent_port,device,threads)
        self.selector=PriorOnly(self.selector);self.metadata.update({"arm":"bc_prior_control"})


def make_policy(selector,port,opponent_port,device="cpu",threads=1):
    return ContactDolphinPolicy(selector,port,opponent_port,device,threads)
