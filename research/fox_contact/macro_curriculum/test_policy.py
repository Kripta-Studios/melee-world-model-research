import numpy as np
from research.fox_contact.macro_curriculum.policy import N_FEATURES, TACTICS, prior_weights


def test_prior_selects_exact_duelist_branch():
    w = prior_weights()
    assert w.shape == (len(TACTICS), N_FEATURES)
    assert np.argmax(w @ np.ones(N_FEATURES)) == 0


def test_tactics_include_requested_families():
    assert {"laser", "usmash", "shield", "grab"} <= set(TACTICS)
