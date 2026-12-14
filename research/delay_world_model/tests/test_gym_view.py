"""Supplementary checks on the offline T-F1-06 comparison tool."""
import pytest
from pathlib import Path
import runpy

view = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools/gym_view.py"))
pack, render = view["pack"], view["render"]


BASE = "name\tstep\trepresentation\thead\trole\t"
ROW = "inv_s0\tfinal\th_pre\tlinear\town\t"
A = BASE+"accuracy\tphase_rel\n"+ROW+"0.93\t\n"
B = BASE+"method\thorizon\tx_rmse_imagined\n"+ROW+"ridge\t2\t0.3\n"


def test_replay_view_separates_horizons_and_missing_fields():
    records = pack(A, B)
    row = records["inv_s0/final/h_pre/linear/own"]
    assert row == {"now": {"accuracy": .93, "phase_rel": None}, "ridge2": {"x_rmse_imagined": .3}}
    html = render(records, "f"*64)
    assert "@@DATA@@" not in html and "f"*64 in html and 'src="' not in html
    assert "GIMNASIO_FUTUROS.tsv" in html and html.count("<h1>") == 1
    assert "</script><img" not in render({"</script><img": None}, "0"*64)


@pytest.mark.parametrize("a,b", [
    (A.replace("inv_s0", "</script>"), B),
    (A, B.replace("ridge", "other")),
    (A, B.replace("own", "opponent")),
    (A, B+ROW+"ridge\t2\t0.5\n"),
    (A+ROW+"0.93\t\n", B),
    (A.replace("0.93", "nan"), B),
    (A.replace("0.93", "inf"), B),
])
def test_replay_view_rejects_bad_inputs(a, b):
    with pytest.raises(ValueError):
        pack(a, b)
