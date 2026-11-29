import numpy as np
from research.fox_contact.expert_iteration.v3_repertoire import FEATURE_NAMES, HORIZON, Executor, Macro

PAD = np.dtype([("buttons", "u2"), ("main_x", "i1"), ("main_y", "i1"),
                ("c_x", "i1"), ("c_y", "i1"), ("l", "u1"), ("r", "u1")])
SLOT = np.dtype([("pos_x","f4"),("pos_y","f4"),("action_id","i4"),("action_frame","i4"),
                 ("jumps_left","i4"),("on_ground","?"),("facing","?"),
                 ("speed_ground_x_self","f4"),("speed_air_x_self","f4"),("speed_x_attack","f4"),
                 ("speed_y_self","f4"),("speed_y_attack","f4")])


def slots(me_x=70, opp_x=0):
    s=np.zeros(2,dtype=SLOT); s[0]["pos_x"]=me_x; s[1]["pos_x"]=opp_x
    s[0]["on_ground"]=s[1]["on_ground"]=True; s[0]["jumps_left"]=s[1]["jumps_left"]=2
    return s


def rows(macro, s=None):
    s=slots() if s is None else s; ex=Executor(); ex.start(macro)
    return np.asarray([ex.step(PAD,s,0,32) for _ in range(HORIZON[macro])],dtype=PAD)


def test_public_abi_and_native_dtype():
    assert len(FEATURE_NAMES)==22
    for macro in Macro:
        out=rows(macro); assert out.dtype==PAD and len(out)==HORIZON[macro]


def test_recovery_points_to_centre_and_up_b_pulses():
    drift=rows(Macro.DRIFT_INWARD); upb=rows(Macro.UP_B,slots(-70,0))
    assert np.all(drift["main_x"]<0)
    assert np.all(drift["buttons"][:2]) and not np.any(drift["buttons"][2:])
    assert np.all(upb["main_x"]>0) and np.all(upb["main_y"]>0)
    assert np.all(upb["buttons"][:2]) and not np.any(upb["buttons"][2:])


def test_attacks_have_distinct_native_signatures():
    shine,bair,finish=rows(Macro.SHINE),rows(Macro.BAIR),rows(Macro.FINISHER)
    assert shine[0]["main_y"]<0 and shine[0]["buttons"]
    assert np.any(bair["buttons"][:4]) and np.all(bair["main_x"]>0)
    assert np.all(finish["c_x"][:2]<0) and not np.any(finish["c_x"][2:])
