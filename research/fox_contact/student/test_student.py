from types import SimpleNamespace
import numpy as np
from research.fox_contact.student.build_dataset import teacher_label
from research.fox_contact.student.model import ACTIONS, SEGMENTS, decode_action, feature_vector
from research.fox_contact.student.dolphin_adapter import StudentDolphinPolicy

def state(x,y,hitstun=0,jumps=2,grounded=True):
    return {"x":x,"y":y,"percent":0.,"hitstun":hitstun,"jumps":jumps,"grounded":grounded,"facing":True}

def test_teacher_segments_cover_three_regimes():
    assert teacher_label(state(0,0),state(30,0),1)[1] == SEGMENTS.index("approach")
    assert teacher_label(state(0,0),state(3,0),1)[1] == SEGMENTS.index("contact")
    assert teacher_label(state(75,-20,jumps=0,grounded=False),state(0,0),1)[1] == SEGMENTS.index("recovery")

def test_features_are_finite_and_stable_width():
    x=feature_vector(state(0,0),state(3,0),68,7)
    assert x.shape==(18,) and x.dtype==np.float32 and np.isfinite(x).all()

def test_decoder_recovery_points_inward():
    out=decode_action("recovery_firefox",toward_right=False,me_x=75)
    assert out["main"][0] < .5 and "BUTTON_B" in out["buttons"]

def test_release_adapter_uses_real_libmelee_position_abi():
    weights = "research/fox_contact/student/weights/student_policy.npz"
    policy = StudentDolphinPolicy(weights, 1, 2)
    player = lambda x, y: SimpleNamespace(position=SimpleNamespace(x=x, y=y),
        percent=0, hitstun_frames_left=0, jumps_left=2, on_ground=True, facing=True)
    gs = SimpleNamespace(players={1: player(0, 0), 2: player(30, 0)}, stage=None)
    out = policy.act(gs)
    assert out is not None and set(out) == {"main", "c", "l", "r", "buttons"}
