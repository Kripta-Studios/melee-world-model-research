import importlib.util
from pathlib import Path

import numpy as np
import pytest


MODULE = Path(__file__).parents[1] / "faynt_dolphin_parity_probe.py"


def load_module():
    spec = importlib.util.spec_from_file_location("faynt_dolphin_parity_probe", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_parity_reports_state_and_first_differing_event():
    probe = load_module()
    probe.assert_exact_parity("airborne", [("main", 0.5, 0.5)], [("main", 0.5, 0.5)])
    with pytest.raises(AssertionError, match="airborne.*event 0"):
        probe.assert_exact_parity("airborne", [("main", 0.5, 0.5)], [("main", 0.6, 0.5)])


def test_positive_application_requires_real_change_and_exact_selector_output():
    probe = load_module()
    sampled = np.array([0.25, 0.5], np.float32)
    selected = np.array([0.75, 0.5], np.float32)
    probe.assert_positive_application(
        "greedy_low_confidence", sampled, selected, selected.copy())
    with pytest.raises(AssertionError, match="did not change"):
        probe.assert_positive_application(
            "greedy_low_confidence", sampled, sampled.copy(), sampled.copy())
    with pytest.raises(AssertionError, match="farm selector"):
        probe.assert_positive_application(
            "greedy_low_confidence", sampled, selected, sampled)
