"""T-F1-06 training transport. Synthetic and offline only."""
from types import SimpleNamespace
import pytest
import numpy as np
from dwm.train import pack_gym, worker_gym, worker_io, lease


def test_gym_worker_denies_every_nontrain_panel_before_gather():
    for split in ("val_a", "val_b", "train", "rpar_val", "test", "test_retired", "independent"):
        with pytest.raises(ValueError):
            pack_gym.training(SimpleNamespace(split=split, games=range(512)), {}, {})
    with pytest.raises(ValueError):
        pack_gym.training(SimpleNamespace(split="rpar_train", games=range(511)), {}, {})


def test_gym_worker_windows_and_targets(monkeypatch):
    cfg = {"seed": 0}
    g = np.repeat(np.arange(512), 16)
    anchors = np.column_stack((g, np.tile(np.arange(20, 36), 512)))
    panel = SimpleNamespace(split="rpar_train", games=range(512), stages=np.zeros(512, np.int64))
    def gather(ids, times):
        assert np.all(np.diff(times, axis=1) == 1) and times.shape[1] == 16
        data = np.zeros((*times.shape, 2, 61), np.float32)
        data[..., 0] = times[:, :, None]
        data[..., 1] = ids[:, None, None]
        data[..., 2] = [1, 2]
        data[..., 18:32] = 77
        return data
    panel.gather = gather
    monkeypatch.setattr(pack_gym.probes, "fixed_anchors", lambda p, c: (anchors, {"games": 512}))
    def labels(data, fields, vocab, settings, stage):
        assert settings == cfg and len(stage) == 16384
        return {("phase", "own"): data[:, 0, 0]}, {"phase": 0}
    monkeypatch.setattr(pack_gym.probes, "targets", labels)
    out, meta = pack_gym.training(panel, cfg, {"vocab": {}})
    assert set(out) == {"windows", "truth", "stage", "classes"} and meta == {"games": 512}
    x = out["windows"].numpy()
    assert x.shape == (16384, 16, 2, 61)
    assert np.all(x[..., 18:32] == 0)
    np.testing.assert_array_equal(x[:, -1, 0, 1], np.repeat(g, 2))
    np.testing.assert_array_equal(x[:, -1, 0, 0], np.repeat(anchors[:, 1], 2))
    np.testing.assert_array_equal(out["truth"]["phase", "own"].numpy(), x[:, -1, 0, 0])
    np.testing.assert_array_equal(x[:, -1, 0, 2], np.tile([1, 2], 8192))


def test_gym_transfer_names_and_bound(tmp_path):
    item = dict(size=1, name="data/gym_train.pt", sha256="0"*64)
    assert len(worker_io.Job(tmp_path/"train", {"inputs": [item]}).files) == 1
    for i, name in enumerate(("data/gym_val_a.pt", "data/gym_train.pt.gz", "../gym_train.pt", "data/a.pt")):
        with pytest.raises(ValueError, match="disallowed"):
            worker_io.Job(tmp_path/str(i), {"inputs": [dict(item, name=name)]})
    assert lease.bound(10800) < 3.2 and lease.bound(10800) > 3.15
    assert lease.printable("readout 4 60 17.50") == ["readout 4 60 17.50"]
    assert lease.printable("readout anything else") == []


def test_gym_transfer_changes_and_replays(monkeypatch):
    transfer = {"evidence": "a"*64}
    monkeypatch.setattr(pack_gym, "stage", lambda key: (transfer, ["expected"], ["approved"]))
    monkeypatch.setattr(pack_gym, "locations", lambda: (None, None))
    with pytest.raises(ValueError, match="match staging"):
        pack_gym.check_request(transfer, ["other"], ["approved"])
    monkeypatch.setattr(pack_gym, "records", lambda path: [dict(event="reserved", transfer=transfer)])
    with pytest.raises(ValueError, match="already submitted"):
        pack_gym.check_request(transfer, ["expected"], ["approved"])
    monkeypatch.setattr(pack_gym, "records", lambda path: [])
    pack_gym.check_request(transfer, ["expected"], ["approved"])


def test_gym_worker_lossless_tensors_and_invalid_digest(tmp_path):
    import torch
    data = {"inputs": torch.arange(9000).reshape(90, 100), "labels": {("a","own"): torch.ones(3)}}
    envelope = worker_gym.compressed(data)
    path = tmp_path/"syn.pt"
    torch.save(envelope, path)
    result = worker_gym.unpack(path)
    assert torch.equal(result["inputs"], data["inputs"])
    assert torch.equal(result["labels"]["a","own"], data["labels"]["a","own"])
    for key, value in (("sha256", "0"*64), ("size", 40)):
        torch.save(dict(envelope, **{key: value}), path)
        with pytest.raises(ValueError):
            worker_gym.unpack(path)

