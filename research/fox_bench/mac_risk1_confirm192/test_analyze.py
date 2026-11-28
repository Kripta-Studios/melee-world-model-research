import importlib.util
from pathlib import Path


MODULE = Path(__file__).with_name("analyze.py")


def load_module():
    spec = importlib.util.spec_from_file_location("risk1_confirm_analyze", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(a, b, score=0.0, stocks_a=1, stocks_b=2, a_port=1):
    return {
        "a": a, "b": b, "a_char": "FOX", "b_char": "FOX", "score": score,
        "stocks_a": stocks_a, "stocks_b": stocks_b, "a_port": a_port,
        "stage": "BATTLEFIELD", "seed": 15048, "timeout": False, "sim": True, "ucf": True,
        "frames": 100, "time": 0,
    }


def test_normalize_preserves_candidate_as_a_when_raw_a():
    module = load_module()
    raw = row(module.CANDIDATE, module.CONTROL, score=1.0, stocks_a=3, stocks_b=0, a_port=2)
    out = module.normalize(raw, candidate_is_a=True, batch_id=1)
    assert (out["a"], out["b"], out["score"], out["stocks_a"], out["stocks_b"], out["a_port"]) == (
        module.CANDIDATE, module.CONTROL, 1.0, 3, 0, 2)


def test_normalize_swaps_score_stocks_and_port_when_raw_b():
    module = load_module()
    raw = row(module.CONTROL, module.CANDIDATE, score=0.0, stocks_a=1, stocks_b=2, a_port=1)
    out = module.normalize(raw, candidate_is_a=False, batch_id=2)
    assert (out["a"], out["b"], out["score"], out["stocks_a"], out["stocks_b"], out["a_port"]) == (
        module.CANDIDATE, module.CONTROL, 1.0, 2, 1, 2)
    assert out["raw_score"] == 0.0 and out["raw_a_port"] == 1


def test_primary_bound_is_strictly_greater_than_half():
    module = load_module()
    scores = [1.0] * 120 + [0.0] * 72
    result = module.primary(scores)
    assert result["score"] == 0.625
    assert result["lower_95_one_sided"] > 0.5
    assert result["passes"] is True
