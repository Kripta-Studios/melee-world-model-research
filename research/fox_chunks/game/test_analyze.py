import importlib.util
from pathlib import Path

MODULE = Path(__file__).with_name("analyze.py")
spec = importlib.util.spec_from_file_location("chunk_game_analyze", MODULE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def rows(reps=1, candidate_wins=3, delta=True):
    out, n = [], 0
    for phase in (["main"] if reps == 1 else ["main", "replica"]):
        for stage in sorted(m.STAGES):
            for port in (1, 2):
                win = n < candidate_wins
                cm = 2 if delta else 0
                for arm, margin in (("control", 0), ("candidate", cm)):
                    out.append({"opponent": "cpu9", "phase": phase, "stage": stage,
                                "candidate_port": port, "policy_seed": 10 + n,
                                "arm": arm, "candidate_stocks": max(margin, 0),
                                "opponent_stocks": max(-margin, 0),
                                "won": win if arm == "candidate" else False})
                n += 1
    return out


def test_main_signal_gate():
    assert m.analyze(rows(), "cpu9", "main")["gate_pass"] is True


def test_stable_gate_requires_six_wins_and_each_cell():
    assert m.analyze(rows(2, 8), "cpu9", "main+replica")["gate_pass"] is True
    assert m.analyze(rows(2, 5), "cpu9", "main+replica")["gate_pass"] is False


def test_rejects_unpaired_rows():
    bad = rows()[:-1]
    try:
        m.analyze(bad, "cpu9", "main")
    except ValueError:
        pass
    else:
        raise AssertionError("unpaired input accepted")
