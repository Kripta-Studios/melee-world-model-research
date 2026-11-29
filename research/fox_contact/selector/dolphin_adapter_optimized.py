"""Future-run variant; never substituted into the already frozen v1 process."""
from __future__ import annotations
from .dolphin_adapter import ContactDolphinPolicy as _V1
from .policy_optimized import ContactSelectorOptimized


class ContactDolphinPolicy(_V1):
    def __init__(self,selector,port,opponent_port,device="cpu",threads=1):
        super().__init__(selector,port,opponent_port,device,threads)
        self.selector=ContactSelectorOptimized(selector)
        self.metadata.update({"adapter":"ContactDolphinPolicy.optimized.v1","selector_thread_limit":1})


def make_policy(selector,port,opponent_port,device="cpu",threads=1):
    return ContactDolphinPolicy(selector,port,opponent_port,device,threads)
