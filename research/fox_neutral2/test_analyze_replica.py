import importlib.util
from pathlib import Path


MODULE = Path(__file__).with_name("analyze_replica.py")


def load_module():
    spec = importlib.util.spec_from_file_location("neutral2_replica", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(a, b, seed, stage, a_port, score, timeout=False):
    return {"a": a, "b": b, "a_char": "FOX", "b_char": "FOX", "seed": seed,
            "stage": stage, "a_port": a_port, "score": score,
            "stocks_a": 2 if score else 0, "stocks_b": 0 if score else 2,
            "timeout": timeout, "sim": True, "ucf": True, "frames": 100, "time": 1.0}


def test_replica_uses_same_seeds_and_reports_order_and_termination_without_pooling():
    m = load_module()
    arm_a, arm_b = [], []
    for i in range(24):
        stage = m.STAGES[(i // 2) % 2]
        candidate_port = 1 + (i % 2)
        arm_a.append(row(m.CANDIDATE, m.CONTROL, 16100 + i, stage, candidate_port, 1.0,
                         timeout=i < 4))
        arm_b.append(row(m.CONTROL, m.CANDIDATE, 16100 + i, stage, 3 - candidate_port, 0.0,
                         timeout=i < 2))
    result = m.analyze_replica(arm_a, arm_b)
    assert result["scope"] == "independent_replica_only; excludes smoke and exploratory_n16"
    assert result["overall"]["games"] == 48 and result["overall"]["wins"] == 48
    assert result["by_raw_order"]["candidate_a"]["games"] == 24
    assert result["by_raw_order"]["candidate_b"]["games"] == 24
    assert result["by_termination"]["timeout"]["games"] == 6
    assert result["by_termination"]["death"]["games"] == 42
    assert result["decision"]["meets_descriptive_consistency_criterion"] is True


def test_replica_rejects_unpaired_seed_sets():
    m = load_module()
    arm_a = [row(m.CANDIDATE, m.CONTROL, 16100 + i, m.STAGES[(i // 2) % 2], 1 + i % 2, 1.0)
             for i in range(24)]
    arm_b = [row(m.CONTROL, m.CANDIDATE, 16101 + i, m.STAGES[(i // 2) % 2], 2 - i % 2, 0.0)
             for i in range(24)]
    try:
        m.analyze_replica(arm_a, arm_b)
    except ValueError as exc:
        assert "same frozen seeds" in str(exc)
    else:
        raise AssertionError("unpaired seed sets accepted")

