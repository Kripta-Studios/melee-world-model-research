import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from adapter import CausalChunkController, causal_events
from meleebot.schema import FRAME


def frame():
    x = np.zeros((), FRAME); x["me"]["stocks"] = 4; x["opp"]["stocks"] = 4
    return x


def test_no_future_access_and_eight_frame_stable_block():
    state = CausalChunkController("chunk_4_8"); calls = 0
    def plan():
        nonlocal calls; calls += 1; return np.arange(32).reshape(8, 4)
    f = frame(); got = [state.act(f, plan)[0].tolist() for _ in range(8)]
    assert calls == 1 and got == np.arange(32).reshape(8, 4).tolist()
    state.act(f, plan); assert calls == 2 and state.completed_lengths == [8]


def test_observed_event_is_only_early_interrupt():
    state = CausalChunkController("chunk_4_8"); calls = 0
    def plan():
        nonlocal calls; calls += 1; return np.zeros((8, 4), np.int64) + calls
    before = frame(); state.act(before, plan); state.act(before, plan)
    now = before.copy(); now["me"]["hitstun"] = 3
    _, audit = state.act(now, plan)
    assert calls == 2 and state.interruptions == 1 and state.completed_lengths == [2]
    assert "me:hitstun_onset" in audit["events"]


def test_event_detector_uses_previous_and_current_only():
    before, now = frame(), frame(); now["opp"]["stocks"] = 3
    assert causal_events(before, now) == ("opp:stock_change",)


def test_unobserved_future_perturbation_is_invariant():
    history = frame(); current = history.copy()
    future_a, future_b = current.copy(), current.copy()
    future_a["me"]["stocks"] = 3; future_b["opp"]["hitstun"] = 20
    # The futures are deliberately never passed to either controller.
    def run(_future):
        state = CausalChunkController("chunk_4_8")
        state.act(history, lambda: np.arange(32).reshape(8, 4))
        return state.act(current, lambda: np.ones((8, 4), np.int64))
    choice_a, audit_a = run(future_a); choice_b, audit_b = run(future_b)
    assert choice_a.tolist() == choice_b.tolist()
    assert audit_a == audit_b

