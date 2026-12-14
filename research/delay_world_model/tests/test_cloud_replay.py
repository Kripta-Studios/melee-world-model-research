"""The packed CPU preflight must exercise lazy parser imports and both real weight paths."""
import os
from pathlib import Path
import tempfile

import pytest

from dwm.cloud import pack, replay, worker
from dwm.registry.records import file_sha, sha


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    s = tmp_path.resolve() / "session"
    g = s / "farm"
    for p in (s / "tmp", s / "deps", g / replay.TREES[0], g / replay.TREES[1]):
        p.mkdir(parents=True)
    source = g / "melee-llm" / replay.ARENA
    source.mkdir(parents=True)
    for i in range(10):
        (source / f"snapshot-{i}").write_bytes(bytes([i]))
    digest = sha({p.name: file_sha(p) for p in source.iterdir()})
    monkeypatch.setitem(replay.rt.MODEL_HASH, "Arena", digest)
    return s, source


def _env(s, root):
    return dict(G=str(s / "farm"), DWM_FIXTURE_SOURCE=str(root), PYTHONPATH="tree:train",
                HOME=str(s / "home"), MELEE_LLM_LIVE=str(s / "farm/melee-llm-dwm"))


def test_projection_has_lazy_imports():
    assert {"train/tests/test_obsring_detail.py", "melee_llm/bots/server.py",
            "melee_llm/bots/protocol.py"} <= set(pack._MD.split())
    assert "dwm/cloud/replay.py" in pack._DWM.split()


@pytest.mark.parametrize("tree", replay.TREES)
def test_fresh_home_only_for_the_historical_child(checkout, tree):
    s, source = checkout
    root = s / "farm" / tree
    env = _env(s, root)
    old = env.copy()
    with tempfile.TemporaryDirectory(dir=s / "tmp") as name:
        tmp = Path(name)
        with replay.child(s, root, tmp, env) as child:
            assert child["MELEE_LLM_LIVE"] == env["MELEE_LLM_LIVE"]
            assert child["PYTHONPATH"] == env["PYTHONPATH"] + os.pathsep + str(s / "deps")
            if tree == "melee-llm-base":
                alias = Path(child["HOME"]) / replay.HISTORICAL
                assert alias.is_symlink() and alias.resolve() == source
                assert alias.parent.resolve() == alias.parent
                assert alias.parent.is_relative_to(tmp)
                assert [alias] == list(alias.parent.iterdir())
            else:
                assert child["HOME"] == env["HOME"]
                assert not list(tmp.iterdir())
        assert env == old
    assert not tmp.exists() and len(list(source.iterdir())) == 10


@pytest.mark.parametrize("issue", ["new", "replace", "link", "different", "tmp", "extra_home", "alias"])
def test_hidden_changes_never_admitted(checkout, issue):
    s, source = checkout
    root = s / "farm/melee-llm-base"
    env = _env(s, root)
    with tempfile.TemporaryDirectory(dir=s / "tmp") as name:
        tmp = Path(name)
        if issue == "new":
            (source / "adapter_config.json").write_text("{}")
        if issue == "link":
            (source / "snapshot-0").rename(tmp.parent / "other")
            (source / "snapshot-0").symlink_to(tmp.parent / "other")
        if issue == "different":
            env["DWM_FIXTURE_SOURCE"] = env["MELEE_LLM_LIVE"]
        if issue == "tmp":
            (tmp / "home").symlink_to(s, target_is_directory=True)
        with pytest.raises(ValueError):
            with replay.child(s, root, tmp, env) as child:
                assert issue in ("replace", "extra_home", "alias")
                alias = Path(child["HOME"]) / replay.HISTORICAL
                if issue == "replace":
                    (source / "snapshot-2").write_bytes(b"bad")
                if issue == "extra_home":
                    (alias.parent / "other").mkdir()
                if issue == "alias":
                    alias.rename(alias.with_name("displaced"))


@pytest.mark.parametrize("result", [b"4 passed in 1.0s", b"3 passed", b"4 passed, 1 skipped", b"4 passed, 2 errors"])
def test_parser_diagnostic_requires_complete_success(tmp_path, monkeypatch, result):
    def execute(command, *, cwd, stdin, stdout, stderr, check):
        assert check is True and cwd == tmp_path / "farm/melee-llm-dwm"
        assert "test_present_parity.py" in command[-3]
        assert "adapter_gamestate_row_roundtrip" in command[-1]
        assert command[-1].count(" or ") == 3
        stdout.write(result + b"\n")

    monkeypatch.setattr(worker.subprocess, "run", execute)
    if result.startswith(b"4 passed in"):
        assert worker._parser_checks(tmp_path, tmp_path) == file_sha(tmp_path / "parser.log")
    else:
        with pytest.raises(ValueError, match="coverage"):
            worker._parser_checks(tmp_path, tmp_path)
