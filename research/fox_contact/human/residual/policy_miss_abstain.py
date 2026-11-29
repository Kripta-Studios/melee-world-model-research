"""Future variant: confirmed conversions plus 60-frame miss-recovery abstention.

This module is intentionally outside the frozen V3 replication.  It addresses
the observed normal-miss punishment without changing those queued experiments.
"""
from __future__ import annotations

from collections import Counter
import numpy as np
from melee_llm.state import SHIELDING, attack_phase, in_hitstun

from research.fox_contact.duelist.policy import DuelistPolicy
from research.fox_contact.student.winner import DECISIONS
from .policy import (ATTACK_ACTIONS, ATTACK_KEYS, CLASSES,
                     ConditionalResidualDuelistPolicy, vec)


class MissRecoveryConditionalPolicy(ConditionalResidualDuelistPolicy):
    """Override only confirmed conversions; cooldown after a 60f damage miss."""

    def __init__(self, port, opponent_port, weights):
        super().__init__(port, opponent_port, weights)
        self.style = "human_conversion_miss_abstain_v1"
        self.exchange = Counter()
        self.pending = None
        self.cooldown = 0

    def _candidate(self, gs):
        base = DuelistPolicy.decide(self, gs)
        if base["action"] not in ATTACK_ACTIONS:
            return base, False
        opp = gs.players[self.opponent_port]
        confirmed = (in_hitstun(opp) or attack_phase(opp) == "endlag" or
                     opp.action in SHIELDING)
        if self.cooldown or self.pending is not None or not confirmed:
            self.exchange["abstain_unconfirmed_or_recovery"] += 1
            return base, False
        logits = self._logits(vec(gs.players[self.port], opp))
        q = np.exp(logits - logits.max()); q /= q.sum()
        idx = int(q.argmax()); threshold = float(self.w["threshold"])
        if float(q[idx]) < threshold:
            self.exchange["abstain_confidence"] += 1
            return base, False
        return dict(DECISIONS[ATTACK_KEYS[idx]]), True

    def step(self, gs):
        if self.executor is None:
            raise RuntimeError("setup required")
        self.frames += 1
        me, opp = gs.players[self.port], gs.players[self.opponent_port]
        self._record_damage(me, opp)
        for name, outcome, _ in self.executor.drain():
            self.outcomes[f"{name}:{outcome}"] += 1
        if self.cooldown:
            self.cooldown -= 1
        if self.pending is not None:
            self.pending["age"] += 1
            if float(opp.percent) > self.pending["opp_percent"] + .25:
                self.exchange["override_hit_within_60"] += 1
                self.pending = None
            elif self.pending["age"] >= 60:
                self.exchange["override_miss_60"] += 1
                self.pending = None
                self.cooldown = 60

        decision, proposed_override = self._candidate(gs)
        reflex = bool(self.executor.cur and self.executor.cur.reflex)
        urgent = (not reflex and decision["action"] == "recover") or (
            me.action in SHIELDING and decision["action"] == "grab")
        current = self.executor.cur.name if self.executor.cur else None
        should_start = ((not reflex and self.executor.idle) or
                        (urgent and current != decision["action"]) or
                        (self.executor.interruptible and decision["action"] not in
                         (current, "approach", "dash_dance")))
        if should_start:
            name = self.executor.start(decision)
            self.decisions[name] += 1
            if proposed_override:
                self.pending = {"age": 0, "opp_percent": float(opp.percent)}
                self.exchange[f"override_started:{name}"] += 1
        self.executor.step(gs)

    def telemetry(self):
        out = DuelistPolicy.telemetry(self)
        out.update({"exchange_counts": dict(self.exchange),
                    "cooldown_remaining": self.cooldown,
                    "pending_override": self.pending is not None,
                    "miss_window_frames": 60})
        return out
