from datetime import datetime
import os
from pathlib import Path
import json
from types import SimpleNamespace
import numpy as np

from dwm.fixtures import fixture_tape, locations, traj_hash
from dwm.registry.records import file_sha, tree, sha


def test_replay_source_allows_only_the_two_reviewed_code_trees(tmp_path):
    import pytest
    from dwm.fixtures import replay_source
    g = Path(os.environ["G"])
    for path in (g / "melee-llm-base", g / "melee-llm-dwm"):
        assert replay_source(path) == path
    for path in (tmp_path, g / "melee-llm"):
        with pytest.raises(ValueError):
            replay_source(path)


def test_fixture_baselines_have_sha(fx_trace, fx_tape):
    directory, baselines = locations()
    base = json.loads((baselines / "m_base_tree.json").read_text())
    assert base["sha256"] == sha(tree(Path(os.environ["G"]) / "melee-llm-base"))
    for name in ("trace_v1", "tape_v1"):
        record = json.loads((baselines / (name + ".json")).read_text())
        assert record["tree"] == base["sha256"]
        assert datetime.fromisoformat(record["fecha_utc"]).utcoffset().total_seconds() == 0
        assert record["sha256"] == file_sha(directory / (name + ".npz"))
        assert record["frames"] == 2000 and record["stages"] == ["BATTLEFIELD", "FINAL_DESTINATION"]
        if name == "trace_v1":
            assert traj_hash(fx_trace) == record["traj_hash"]
    assert fx_trace["obs"].shape == (2000, 2)
    assert fx_trace["chosen"].shape == (2000, 2, 2, 13)
    assert fx_trace["offsets"].shape == (4001,) and np.all(np.diff(fx_trace["offsets"]) > 0)
    assert len(fx_trace["events"]) == fx_trace["offsets"][-1]
    np.testing.assert_array_equal(fx_trace["applied"][1:], fx_trace["sent"][:-1])
    np.testing.assert_array_equal(fx_tape, fixture_tape())


def test_toy_sentinel_and_reference_tape(fx_toy, fx_sentinel):
    encoder, add = fx_toy
    x = np.arange(6, dtype=float)
    y = encoder(x)
    y[0] = 100
    assert x[0] == 0
    np.testing.assert_array_equal(add.predict(x, np.ones((3, 4))), [3, 4, 5, 6, 4, 5])
    assert [fx_sentinel(SimpleNamespace(p1=SimpleNamespace(x=i))) for i in (-9, 0, 10)] == [0, 1, 2]
    values = fixture_tape(9)
    assert values.shape == (9, 2, 2)
    assert np.all((values >= 0) & (values < 1)) and len(np.unique(values)) == 36
    np.testing.assert_array_equal(fixture_tape(10)[:9], values)
