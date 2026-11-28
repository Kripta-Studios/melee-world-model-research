import importlib.util
from pathlib import Path


MODULE = Path(__file__).with_name("analyze.py")


def load_module():
    spec = importlib.util.spec_from_file_location("neutral2_analyze", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(a, b, seed, stage, a_port, score, stocks_a, stocks_b):
    return {"a": a, "b": b, "a_char": "FOX", "b_char": "FOX", "seed": seed,
            "stage": stage, "a_port": a_port, "score": score, "stocks_a": stocks_a,
            "stocks_b": stocks_b, "timeout": False, "sim": True, "ucf": True,
            "frames": 100, "time": 1.0}


def test_normalize_raw_b_swaps_candidate_score_stocks_and_port():
    m = load_module()
    raw = row(m.CONTROL, m.CANDIDATE, 16004, "BATTLEFIELD", 1, 0.0, 0, 2)
    out = m.normalize(raw, candidate_is_a=False, seed_slot=2)
    assert (out["a"], out["b"], out["score"], out["stocks_a"], out["stocks_b"], out["a_port"]) == (
        m.CANDIDATE, m.CONTROL, 1.0, 2, 0, 2)
    assert out["raw_score"] == 0.0 and out["raw_a_port"] == 1
    assert out["seed_slot"] == 2 and out["order_arm"] == "candidate_b"
    assert "block" not in out


def test_analyze_requires_balanced_stage_port_and_order_cells(tmp_path):
    m = load_module()
    rows = []
    for i in range(16):
        candidate_is_a = (i // 4) % 2 == 0
        stage = m.STAGES[(i // 2) % 2]
        candidate_port = 1 + (i % 2)
        raw_a_port = candidate_port if candidate_is_a else 3 - candidate_port
        a, b = (m.CANDIDATE, m.CONTROL) if candidate_is_a else (m.CONTROL, m.CANDIDATE)
        score = 1.0 if candidate_is_a else 0.0
        rows.append(row(a, b, 16000 + i, stage, raw_a_port, score,
                        2 if score else 0, 0 if score else 2))
    result = m.analyze_rows(rows, first_seed=16000, games=16)
    assert result["overall"]["wins"] == 16
    assert result["design"]["raw_order"] == {"candidate_a": 8, "candidate_b": 8}
    assert result["by_raw_order"]["candidate_a"]["wins"] == 8
    assert result["by_raw_order"]["candidate_b"]["wins"] == 8
    assert set(result["by_stage_port"]) == {"BATTLEFIELD/P1", "BATTLEFIELD/P2",
                                           "FINAL_DESTINATION/P1", "FINAL_DESTINATION/P2"}

