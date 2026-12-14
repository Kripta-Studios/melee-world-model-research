"""Replay gym inputs tested solely with synthetic rows and in-memory metadata."""
from types import SimpleNamespace

import numpy as np
import pytest

from dwm.eval import field_scores, gym_inputs as inputs


@pytest.fixture
def schema(monkeypatch):
    continuous = [name for name in field_scores.FIELDS if name not in ("action", "jumps_left", "facing")]
    e = SimpleNamespace(CONT=continuous, I_ACT=11, I_JMP=12, I_FAC=13, I_AIR=14, I_STK=15,
                        STAGES=inputs.windows.STAGES)
    class Vocab:
        n_act = 179

        def __init__(self, source):
            assert source == "synthetic vocabulary"

        def act(self, raw):
            return raw.long()

    def module(name):
        assert name == "data"
        return SimpleNamespace(Vocab=Vocab)

    monkeypatch.setattr(inputs.leak, "authority", lambda: e)
    monkeypatch.setattr(inputs.leak, "e1_module", module)
    return e


def _cfg():
    return dict(roles=["own", "opponent"], perspectives=[0, 1], fields=list(field_scores.FIELDS),
                training_games=512, validation_games=128, anchors_per_game=16,
                execution=dict(stages=list(inputs.windows.STAGES), edge=[60.] * 6,
                               below=-6., dead_max_action=10))


def test_gym_input_views_horizons_and_projectile_ownership(schema, monkeypatch):
    e = schema
    physical = []
    for game in (0, 1):
        x = np.zeros((80, 2, 61), np.float32)
        x[:, :, e.CONT.index("action_frame")] = np.arange(80)[:, None] + [0, 100] + 1000*game
        x[:, :, e.CONT.index("pos_x")] = [0., 80.]
        x[:, :, e.I_ACT] = [32, 57]
        x[:, :, e.I_FAC] = [-1, 1]
        x[:, :, e.I_JMP] = [1, 2]
        x[:, :, e.I_AIR] = x[:, :, e.I_STK] = 1
        x[:, :, 33] = 1  # projectile present, initially owned by slot 0
        x[:, :, 35] = np.arange(80)[:, None]
        physical.append(x)
    blk = inputs.windows.ArrayBlock(physical)
    blk.stages[1] = 0
    blk.games[1]["stage"] = inputs.windows.STAGES[0]
    anchors = np.array([[0, 15], [0, 48], [1, 43], [1, 67]], np.int64)
    # Force bounded gathers across the game boundary and an incomplete final chunk.
    monkeypatch.setattr(inputs.windows, "MAX_CHUNK", 3*2*28)
    sizes = []
    gather = blk.gather

    def bounded(g, rows):
        assert 2*rows.size <= inputs.windows.MAX_CHUNK
        sizes.append(len(g))
        return gather(g, rows)

    monkeypatch.setattr(blk, "gather", bounded)
    target_calls = []
    target = inputs.probes.targets

    def counted(rows, *args):
        target_calls.append(rows.shape)
        return target(rows, *args)

    monkeypatch.setattr(inputs.probes, "targets", counted)
    meta = dict(observations=8)
    data = inputs._assemble(blk, _cfg(), dict(vocab="synthetic vocabulary"), anchors, meta)
    assert sizes == [3, 1] and target_calls == [(48, 2, 33)]
    assert data["meta"] is meta
    assert data["rows"].shape == (8, 28, 2, 61) and data["rows"].dtype == np.float32
    assert all(data[k].dtype == np.int64 for k in ("games", "stage", "frames", "external"))
    np.testing.assert_array_equal(data["games"], np.repeat([0, 1], 4))
    np.testing.assert_array_equal(data["frames"], np.repeat(anchors[:, 1], 2))
    np.testing.assert_array_equal(data["stage"], np.repeat([4, 0], 4))
    np.testing.assert_array_equal(data["external"], np.repeat([31, 2], 4))
    assert tuple(data["truth"]) == (0, 1, 2, 4, 6, 12)
    assert tuple(data["classes"]) == field_scores.FIELDS + ("recovery",)
    assert data["classes"]["action"] == 179 and data["classes"]["recovery"] == 2
    for i, (game, f) in enumerate(anchors):
        expected = physical[game][f-15:f+13]
        np.testing.assert_array_equal(data["rows"][2*i], expected)
        other = expected[:, ::-1].copy()
        other[:, :, 34] = 1.
        np.testing.assert_array_equal(data["rows"][2*i+1], other)
        for h, truth in data["truth"].items():
            assert len(truth) == 30
            for slot, role in enumerate(("own", "opponent")):
                for view in (0, 1):
                    j = 2*i + view
                    port = slot ^ view
                    assert truth["action_frame", role][j] == f + h + 100*port + 1000*game
                    assert truth["action", role][j] == (32, 57)[port]
                    assert truth["facing", role][j] == 2*port
                    assert truth["jumps_left", role][j] == 1+port
                    assert truth["recovery", role][j] == port
    with pytest.raises(IndexError):
        inputs._gather(blk, np.array([[0, 68]]))


def test_gym_perturbations_are_independent_final_frame_interventions(schema, monkeypatch):
    checks = []
    monkeypatch.setattr(inputs.leak, "authority", lambda: checks.append(True) or schema)
    x = np.arange(3*16*2*61, dtype=np.float32).reshape(3, 16, 2, 61)
    x[:, -1, :, schema.I_FAC] = [[0., -1.], [1., -0.], [-1., 1.]]
    clean = x.copy()
    x.setflags(write=False)
    changes = dict(inputs.perturbed(x))
    assert checks == [True]
    assert list(changes) == ["action_frame/own", "facing/own", "action_frame/opponent", "facing/opponent"]
    for key, changed in changes.items():
        field, role = key.split("/")
        slot = int(role == "opponent")
        expected = clean.copy()
        if field == "facing":
            facing = expected[:, -1, slot, schema.I_FAC]
            facing[facing != 0] *= -1
        else:
            expected[:, -1, slot, schema.CONT.index(field)] += 1
        assert changed.tobytes() == expected.tobytes()
        assert not np.shares_memory(changed, x)
        changed.fill(-1)
    np.testing.assert_array_equal(x, clean)
    for wrong in (x[:, 1:], x.astype(np.float64), np.zeros((1, 28, 2, 61), np.float32)):
        with pytest.raises(ValueError):
            list(inputs.perturbed(wrong))


def test_gym_panel_denies_non_development_or_wrong_size_before_anchors(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unapproved request reached the anchor path")

    monkeypatch.setattr(inputs.probes, "fixed_anchors", forbidden)
    monkeypatch.setattr(inputs.access, "require", lambda *args, **kwargs: None)
    for split in ("val_b", "test", "rpar_val", "rpar_val_a", "train"):
        with pytest.raises(PermissionError):
            inputs.panel(SimpleNamespace(split=split), {}, {})
    for split, size in (("rpar_train", 511), ("val_a", 127), ("val_a", 129)):
        blk = SimpleNamespace(real=True, closed=False, split=split, games=[None]*size)
        with pytest.raises(ValueError):
            inputs.panel(blk, _cfg(), {})


@pytest.mark.parametrize("split,size", [("rpar_train", 512), ("val_a", 128)])
def test_gym_panel_binds_frozen_cohort_and_anchor_order(split, size, monkeypatch):
    games = tuple(dict(sha1=f"{i:040x}", stage=31, split=split, n=500, start=500*i) for i in range(size))
    blk = SimpleNamespace(real=True, closed=False, split=split, games=games,
                          catalog=SimpleNamespace(selection=lambda *args: games),
                          index_sha=inputs.leak.cohort_key(games))
    calls = []
    monkeypatch.setattr(inputs.access, "require", lambda resource, phase: calls.append((resource, phase)))
    monkeypatch.setattr(inputs.leak, "compare_train_key", lambda *args: calls.append("train_key"))
    anchors = np.column_stack((np.repeat(np.arange(size), 16), np.tile(np.arange(16)+135, size)))
    meta = dict(observations=32*size)
    monkeypatch.setattr(inputs.probes, "fixed_anchors", lambda block, cfg: (anchors, meta))
    monkeypatch.setattr(inputs, "_assemble", lambda block, cfg, info, a, m: (a, m))
    a, m = inputs.panel(blk, _cfg(), {})
    assert a is anchors and m is meta and calls == [(split, "F1"), "train_key"]
    anchors[0, 0] = 1
    with pytest.raises(ValueError, match="anchors"):
        inputs.panel(blk, _cfg(), {})
    blk.index_sha = "different"
    with pytest.raises(ValueError, match="cohort"):
        inputs.panel(blk, _cfg(), {})
