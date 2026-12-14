"""Synthetic, CPU-only checks of matrix evidence. No replays or trainer needed."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from dwm.data.windows import draw, eval_anchors
from dwm.models.encoders import count_modules
from dwm.registry.records import canonical, file_sha, sha
from dwm.train import matrix_validation as mv, recipes


class Tiny(nn.Module):
    """Keep the distinction between encoder, auxiliary weights and fixed buffers."""
    def __init__(self, cfg, info, device="cpu"):
        super().__init__()
        assert str(device) == "cpu"
        dim = cfg["encoder"]["latent_dim"]
        self.encoder = nn.Linear(2, dim)
        self.encoder.latent_dim = self.encoder.rep_dim = dim
        self.encoder.register_buffer("mu", torch.tensor(info["stats"]["mu"]))
        if cfg["encoder"]["train"]:
            self.readout = nn.Linear(dim, 2)
        else:
            self.requires_grad_(False)


def _digest(encoder):
    h = hashlib.sha256()
    for key, tensor in sorted(encoder.state_dict().items()):
        x = tensor.numpy()
        h.update(canonical([key, str(x.dtype), list(x.shape)]))
        h.update(x.tobytes())
    return h.hexdigest()


def _study():
    def cohort(n):
        return dict(stages=[i % 6 for i in range(n)], lengths=[400 + i % 7 for i in range(n)],
                    selection=sha(n))
    train, val = cohort(512), cohort(128)
    info = dict(train_games=512, train_rows=sum(train["lengths"]), train_index_sha=train["selection"],
                vocab=dict(actions=[11, 12], sticks=[12960], csticks=[12960]),
                stats=dict(mu=[0.] * 12, sd=[1.] * 12, dsd=[1.] * 12))
    games = [dict(sha1=f"{i:040x}", n=n) for i, n in enumerate(val["lengths"])]
    anchors = eval_anchors(SimpleNamespace(real=False, games=games), 4).tolist()
    inputs = dict(train=dict(selection=train["selection"]), val=dict(selection=val["selection"]),
                  val_anchors=sha(anchors), stats_sha256=sha(info), queue_regime="proxy offline")
    return dict(train=train, validation=val, inputs=inputs, anchors=anchors, normalization=info)


def _log(path, r, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    r["log_sha256"] = file_sha(path)


def _save(path, r, doc):
    torch.save(doc, path)
    r["files"][path.stem] = dict(file=path.name, bytes=path.stat().st_size, sha256=file_sha(path),
                                 encoder_sha256=doc["encoder_sha256"], step=doc["step"])


@pytest.fixture
def make_run(tmp_path, monkeypatch):
    monkeypatch.setattr(mv, "EncoderObjective", Tiny)

    def make(alias="inv", seed=0, updates=4000):
        path = Path(__file__).resolve().parents[1] / "configs" / ("enc_" + alias + ".json")
        cfg = recipes.read(path)
        control = not cfg["encoder"]["train"]
        total = 0 if control else updates
        cfg["optimization"]["updates"] = total
        cfg["weights"]["state"] *= 1.25
        batch, c = cfg["optimization"]["batch"], cfg["sampling"]
        study = _study()
        info = study["normalization"]
        model = Tiny(cfg, info)
        rng = np.random.default_rng(seed)
        train = SimpleNamespace(real=True, lengths=np.array(study["train"]["lengths"]))
        pick = draw(train, rng, batch, (4,), 16, 12)
        delays = rng.choice(c["delays"], size=batch, p=c["probabilities"])
        first = sha([x.tolist() for x in (pick.game, pick.anchor, pick.port, delays)])
        val = np.random.default_rng(20261212).choice(c["delays"], 2048, p=c["probabilities"])
        hist = {str(d): 2 * val.tolist().count(d) for d in c["delays"]}
        stamp = "2026-12-13T04:00:00Z"
        env = dict(platform="Linux", device="cuda", gpu="NVIDIA GeForce RTX 4090", numpy="2.5.5",
                   torch="2.9.1+cu128", cuda="12.8", python="3.12.3", deterministic=True, cudnn=91002)
        argv = ["/workspace/f1/code/dwm/train/run_matrix.py", "--matrix", "configs/matrix_F1.json",
                "--out", "/workspace/f1/out/enc", "--manifest", "/workspace/f1/out/F1/runs.json"]
        common = dict(inputs=study["inputs"], seed=seed, code_rev=sha("revision"),
                      train_index_sha=info["train_index_sha"], config_sha256=sha(recipes.plain(cfg)))
        elapsed = total / 10 + 1
        r = dict(common, schema="dwm-encoder-run/1", mode="matrix", alias=alias, iterations=total,
                 updates=total, control=control, parameters=count_modules(model), argv=argv,
                 started_utc=stamp, finished_utc="2026-12-13T04:09:00Z", elapsed_s=elapsed,
                 environment=env, source_sha256=file_sha(path), budget_sha256=sha("budget"),
                 first_draw=None if control else first, gradient_medians={}, files={},
                 positions=total * batch, profile_steps=min(200, total), gpu_h=elapsed / 3600,
                 peak_rss_bytes=500, peak_vram_bytes=300, reserved_vram_bytes=400,
                 first_200_positions_s=None if control else 10 * batch, profile_seconds=0. if control else 20.,
                 validation=dict(anchors=2048, observations=4096, delays=hist))
        if control:
            rows = [dict(utc=stamp, iteration=0, step=0, val_a=dict(code_rms=1.))]
        else:
            parts = {k: 1. for k, w in cfg["weights"].items() if w > 0}
            values = dict(parts, total=float(len(parts)), simultaneous=0., action_acc=0.,
                          other_rate=1., persistence=.5)
            rows = []
            for i in [1, *range(50, total + 1, 50)]:
                row = dict(utc=stamp, step=i, iteration=i, positions_s=10 * batch,
                           train=dict(values, grad_norm=1.))
                if i % (total // 10) == 0:
                    row["val_a"] = values
                rows.append(row)
        _log(tmp_path / "log.jsonl", r, rows)
        tags = {f"step_{i}": i for i in [0, 500, 1000, 2000, 4000]}
        tags["final"] = total
        for tag, step in tags.items():
            step = 0 if control else step
            with torch.no_grad():
                model.encoder.bias.fill_(step / 1000)
            doc = dict(common, schema="dwm-encoder/1", step=step, config=recipes.plain(cfg),
                       latent_dim=model.encoder.latent_dim, rep_dim=model.encoder.rep_dim,
                       vocab=info["vocab"], stats=info["stats"], model=model.state_dict(),
                       encoder_sha256=_digest(model.encoder))
            _save(tmp_path / (tag + ".pt"), r, doc)
        r["initial_encoder_sha256"] = r["files"]["step_0"]["encoder_sha256"]
        r["final_encoder_sha256"] = r["files"]["final"]["encoder_sha256"]
        return tmp_path, r, cfg, alias, seed, study, file_sha(path), sha("budget"), sha("revision")

    return make


@pytest.mark.parametrize("alias", recipes.VARIANTS)
def test_matrix_six_safe_snapshots_and_controls(make_run, monkeypatch, alias):
    args = make_run(alias, 2 if alias in recipes.VARIANTS[:3] else 0, 5000 if alias == "rec" else 4000)
    calls = []
    load = torch.load

    def checked(*a, **kwargs):
        assert kwargs == dict(map_location="cpu", weights_only=True)
        calls.append(True)
        return load(*a, **kwargs)

    monkeypatch.setattr(torch, "load", checked)
    before = torch.random.get_rng_state()
    assert mv.validate(*args) is None
    assert len(calls) == 6 and torch.equal(before, torch.random.get_rng_state())


def test_matrix_checks_every_hash_before_loading_any_weight(make_run, monkeypatch):
    args = make_run()
    args[1]["files"]["final"]["sha256"] = sha("wrong")
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("unverified deserialization"))
    with pytest.raises(ValueError, match="digest"):
        mv.validate(*args)


@pytest.mark.parametrize("key,value", [
    ("seed", False), ("mode", "pilot"), ("source_sha256", sha("effective")),
    ("budget_sha256", sha("other")), ("config_sha256", sha("source")), ("code_rev", sha("other")),
    ("first_draw", sha("other")), ("positions", 1), ("profile_seconds", 21.), ("gpu_h", 0.),
    ("peak_rss_bytes", 0), ("reserved_vram_bytes", 1), ("first_200_positions_s", float("inf")),
    ("gradient_medians", {"state": 1.}), ("parameters", {}), ("updates", 5000),
])
def test_matrix_rejects_bad_record(make_run, key, value):
    args = make_run()
    args[1][key] = value
    with pytest.raises(ValueError):
        mv.validate(*args)


@pytest.mark.parametrize("key,value", [
    ("first_draw", sha("sample")), ("profile_seconds", 1.), ("first_200_positions_s", 40.),
    ("iterations", 1), ("profile_steps", 1), ("updates", 1),
])
def test_matrix_control_never_trains(make_run, key, value):
    args = make_run("rnd64")
    args[1][key] = value
    with pytest.raises(ValueError):
        mv.validate(*args)


def test_matrix_rebuilds_validation_panel_and_checks_environment(make_run):
    args = make_run()
    r = args[1]
    r["environment"]["deterministic"] = False
    with pytest.raises(ValueError, match="environment"):
        mv.validate(*args)
    r["environment"]["deterministic"] = True
    r["validation"]["delays"]["4"] += 2
    r["validation"]["delays"]["6"] -= 2
    with pytest.raises(ValueError, match="validation"):
        mv.validate(*args)
    args[5]["anchors"][0][1] += 4
    with pytest.raises(ValueError, match="anchors"):
        mv.validate(*args)


@pytest.mark.parametrize("edit", [
    lambda rows: rows.pop(1),
    lambda rows: rows.insert(1, rows[1]),
    lambda rows: rows[-1].pop("val_a"),
    lambda rows: rows[0].update(val_a=rows[-1]["val_a"]),
    lambda rows: rows[0]["train"].pop("inverse"),
    lambda rows: rows[0]["train"].update(total=500),
    lambda rows: rows[0].update(positions_s=0.),
    lambda rows: rows[-1]["val_a"].update(events=float("nan")),
])
def test_matrix_rejects_rehashed_bad_log(make_run, edit):
    args = make_run()
    path = args[0] / "log.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    edit(rows)
    _log(path, args[1], rows)
    with pytest.raises(ValueError):
        mv.validate(*args)


@pytest.mark.parametrize("edit", [
    lambda doc: doc["config"].update(alias="rec"),
    lambda doc: doc["inputs"].update(queue_regime="other"),
    lambda doc: doc["stats"]["sd"].__setitem__(0, 3.),
    lambda doc: doc["vocab"]["actions"].append(32),
    lambda doc: doc["model"].pop("readout.bias"),
    lambda doc: doc["model"].update(extra=torch.zeros(1)),
    lambda doc: doc["model"].update({"readout.bias": torch.zeros(3)}),
    lambda doc: doc["model"].update({"readout.bias": torch.zeros(2, dtype=torch.float64)}),
    lambda doc: doc["model"]["readout.bias"].fill_(float("inf")),
    lambda doc: doc["model"]["encoder.mu"].add_(1),
    lambda doc: doc["model"]["encoder.bias"].add_(1),
    lambda doc: doc["model"]["readout.bias"].add_(1),  # final must match step_4000, even outside encoder
])
def test_matrix_rejects_rehashed_bad_checkpoint(make_run, edit):
    args = make_run()
    path = args[0] / "final.pt"
    doc = torch.load(path, map_location="cpu", weights_only=True)
    edit(doc)
    _save(path, args[1], doc)
    with pytest.raises(ValueError):
        mv.validate(*args)
