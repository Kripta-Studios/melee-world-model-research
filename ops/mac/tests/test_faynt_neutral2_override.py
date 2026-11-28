import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np


MODULE = Path(__file__).parents[1] / "faynt_neutral2_override.py"


def load_module():
    spec = importlib.util.spec_from_file_location("faynt_neutral2_override", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def game(*, x=0, y=0, percent=40, on_ground=True, rival_y=0):
    return SimpleNamespace(
        p0=SimpleNamespace(x=x, y=y, percent=percent, on_ground=on_ground),
        p1=SimpleNamespace(y=rival_y),
    )


def test_low_confidence_neutral_sample_is_replaced_by_greedy_proposal():
    m = load_module()
    sampled = np.array([0.2, 0.5, 0.5, 0.5, 0, 1, 0], np.float32)
    greedy = np.array([0.8, 0.5, 0.5, 0.5, 0, 0, 1], np.float32)
    chosen, reason = m.select_neutral2(game(), sampled, greedy, -5.0, -2.5)
    assert reason == "greedy_low_confidence"
    assert chosen.tolist() == greedy.tolist()
    assert not np.shares_memory(chosen, greedy)


def test_selector_passes_through_confident_or_ineligible_samples():
    m = load_module()
    sampled = np.array([0.2, 0.5], np.float32)
    greedy = np.array([0.8, 0.5], np.float32)
    cases = [
        (game(), -3.0, -1.1, "confidence_margin_below_threshold"),
        (game(x=50), -8.0, -1.0, "ineligible_context"),
        (game(on_ground=False), -8.0, -1.0, "ineligible_context"),
        (game(percent=100), -8.0, -1.0, "ineligible_context"),
    ]
    for state, sampled_logp, greedy_logp, expected in cases:
        chosen, reason = m.select_neutral2(state, sampled, greedy, sampled_logp, greedy_logp)
        assert reason == expected
        assert chosen.tolist() == sampled.tolist()
        assert not np.shares_memory(chosen, sampled)


def test_identical_proposals_do_not_count_as_intervention_and_metrics_are_explicit():
    m = load_module()
    proposal = np.array([0.5, 0.5], np.float32)
    chosen, reason = m.select_neutral2(game(), proposal, proposal, -9.0, -1.0)
    assert reason == "same_proposal"
    metrics = m.SelectorMetrics()
    metrics.observe(reason, sampled_logp=-9.0, greedy_logp=-1.0)
    assert metrics.summary() == {
        "frames": 1,
        "reasons": {"same_proposal": 1},
        "selected": 0,
        "mean_logp_advantage_on_eligible_disagreement": None,
    }


def test_mode_parser_requires_explicit_supported_value():
    m = load_module()
    assert m.neutral2_requested("faynt:10M-Arena/FOX") is False
    assert m.neutral2_requested("faynt:10M-Arena,neutral2=1/FOX") is True
    try:
        m.neutral2_requested("faynt:10M-Arena,neutral2=maybe/FOX")
    except ValueError as exc:
        assert "neutral2" in str(exc)
    else:
        raise AssertionError("invalid neutral2 value accepted")

