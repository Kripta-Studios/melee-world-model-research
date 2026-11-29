"""Thread-capped, output-identical selector for future arena launches."""
from __future__ import annotations
import numpy as np
from threadpoolctl import threadpool_limits
from .policy import ContactSelector
from .features import live_feature


class ContactSelectorOptimized(ContactSelector):
    def select(self,history,candidates,sequences,stage):
        if not (len(candidates)==len(sequences) and candidates):raise ValueError("candidates/sequences must have equal nonzero length")
        x=np.stack([live_feature(history,seq,stage,c.logp) for c,seq in zip(candidates,sequences)])
        with threadpool_limits(limits=1):scores=np.asarray(self.model.predict(x),dtype=float)
        best=int(np.argmax(scores));margin=float(scores[best]-scores[0]);selected=best if margin>=self.threshold else 0
        return selected,{"selected":selected,"proposed":best,"changed":selected!=0,"margin_over_prior":margin,"threshold":self.threshold,"scores":scores.tolist(),"candidate_logp":[float(c.logp) for c in candidates],"thread_limit":1}


def neutral_free(frame):
    return all(float(frame[side][field])<=0 for side in ("me","opp") for field in ("hitstun","hitlag"))


class NeutralOnlySelector(ContactSelectorOptimized):
    """Preserve BC defensive/punish timing; rerank only mutually free states."""
    def select(self,history,candidates,sequences,stage):
        if not neutral_free(history[-1]):
            return 0,{"selected":0,"proposed":0,"changed":False,"neutral_gate":False,
                      "candidate_logp":[float(c.logp) for c in candidates],"thread_limit":1}
        selected,audit=super().select(history,candidates,sequences,stage);audit["neutral_gate"]=True
        return selected,audit
