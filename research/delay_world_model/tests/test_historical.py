"""Counterexamples for the once-only historical comparators, without the farm."""
import copy
import pytest

from dwm.farm.historical import CELLS, FOX, STAGES, YOSHI, _argv, graph_noise, normalize
from dwm.registry.records import canonical, publication


def sample():
    return [dict(a=FOX[0], b=FOX[1], a_char="FOX", b_char="FOX", sim=True, ucf=True,
                 time=float(i), seed=20144+i, stage=STAGES[i//2%6], a_port=1+i%2,
                 score=1., stocks_a=2, stocks_b=0, frames=500+i, timeout=False)
            for i in range(48)]


def test_order_time_observer_and_every_other_byte():
    original = sample()
    transformed = [dict(x, time=x["time"]+.01, telemetry={"idle": True}) for x in reversed(original)]
    a = normalize(original, "B")
    b = normalize(transformed, "P1")
    assert canonical(a) == canonical(b)
    for k, v in (("frames", 10), ("extra", True), ("stocks_a", 1), ("timeout", True)):
        changed = copy.deepcopy(transformed)
        changed[0][k] = v
        assert canonical(a) != canonical(normalize(changed, "P1"))


@pytest.mark.parametrize("field,value", [("seed", 20145), ("stage", STAGES[1]), ("a_port", 2),
    ("score", 0.), ("a", YOSHI[0]), ("ucf", False), ("sim", False), ("frames", 0),
    ("time", float("nan")), ("stocks_a", 5)])
def test_wrong_lane_protocol_rejected(field, value):
    changed = sample()
    changed[0][field] = value
    with pytest.raises(ValueError):
        normalize(changed, "P1")


def test_missing_or_unpaired_and_graph_score():
    with pytest.raises(ValueError):
        normalize(sample()[1:], "B")
    original = normalize(sample(), "P1")
    with pytest.raises(ValueError):
        graph_noise(original, original[::-1])
    other = copy.deepcopy(original)
    other[1].update(score=0., stocks_a=0, stocks_b=1)
    other[5]["frames"] += 1
    noise = graph_noise(original, other)
    assert noise["changed_scores"] == [20145] and noise["changed_rows"] == 2
    assert noise["difference"] == -1 and noise["absolute_pp"] == 100/48


def test_one_shot_reservation_excludes_retry_and_origin_is_fixed(tmp_path):
    assert list(CELLS) == ["B", "P1", "P2", "P0"]
    for k in CELLS:
        expected = YOSHI if k == "P0" else FOX
        assert _argv(k)[1:] == ["-m", "farm.run", *expected[:2], "--games", "48", "--lanes", "48",
                                "--seed", str(expected[2]), "--out", k]
    claim = tmp_path/"P0.history.claim"
    publication(claim, b"allocated")
    with pytest.raises(FileExistsError):
        publication(claim, b"replaced")
    assert claim.read_bytes() == b"allocated"
