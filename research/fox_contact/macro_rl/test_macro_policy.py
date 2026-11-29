from research.fox_contact.macro_rl.macro_policy import BOUNDS, MacroParams


def test_params_round_trip_and_bounds():
    p = MacroParams()
    q = MacroParams.from_vector(p.vector())
    assert p == q and len(BOUNDS) == len(p.vector())


def test_integer_macro_duration():
    p = MacroParams.from_vector([17, 62, 12, 29, 42, 18, 8.7])
    assert p.approach_frames == 9
