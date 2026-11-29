import numpy as np
import pytest

from research.fox_contact.human.contact_policy import (
    FEATURE_NAMES, MACROS, decode_macro, observation_to_features,
)


def test_abi_rejects_missing_and_nonfinite():
    obs = {name: 0.0 for name in FEATURE_NAMES}
    assert observation_to_features(obs).shape == (len(FEATURE_NAMES),)
    del obs[FEATURE_NAMES[0]]
    with pytest.raises(ValueError):
        observation_to_features(obs)
    obs = {name: 0.0 for name in FEATURE_NAMES}; obs[FEATURE_NAMES[0]] = np.nan
    with pytest.raises(ValueError):
        observation_to_features(obs)


def test_macro_mirroring_and_shape():
    right = decode_macro(MACROS.index("APPROACH"), True)
    left = decode_macro(MACROS.index("APPROACH"), False)
    assert len(right) == len(left) == 4
    assert right[0]["stick"][0] == -left[0]["stick"][0] == 80
    assert set(right[0]) == {"stick", "cstick", "trigger", "buttons"}
