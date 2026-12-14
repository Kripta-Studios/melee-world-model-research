"""Synthetic distribution records and ELF fixtures. No installed venv is needed."""
import base64
import csv
import hashlib
import struct

import pytest

from dwm.cloud import deps


def _record(name, data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
    return name, "sha256=" + digest, len(data)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    g = tmp_path / "melee-farm"
    vendor = g / "melee-llm/vendor"
    site = vendor / "Faynt-Tournament" / deps._SITE
    dist = "numpy-2.5.5"
    record = site / (dist + ".dist-info/RECORD")
    record.parent.mkdir(parents=True)
    source = site / "numpy/__init__.py"
    source.parent.mkdir()
    source.write_bytes(b"version = 1\n")
    editable = vendor / "slippi-ai/slippi_ai/eval_lib.py"
    editable.parent.mkdir(parents=True)
    editable.write_bytes(b"pass\n")
    with record.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(_record("numpy/__init__.py", source.read_bytes()))
        # None of these targets exists. Selection must exclude them before opening.
        for excluded in ("../../../bin/f2py", "numpy/.env", "numpy/tests/test_array.py",
                         "sitecustomize.py", dist + ".dist-info/direct_url.json"):
            writer.writerow((excluded, "", ""))
    monkeypatch.setenv("G", str(g))
    monkeypatch.setattr(deps, "_FAYNT", [dist])
    monkeypatch.setattr(deps, "_PLAT", [])
    monkeypatch.setattr(deps, "_SCIPY", [])
    monkeypatch.setattr(deps, "_SLIPPI", {"slippi_ai": ["eval_lib"]})
    monkeypatch.setattr(deps, "_INPUT_SHA", deps._fingerprint(deps._plan(g)))
    return g, record, source, editable


def test_only_relative_regular_imports_in_snapshot(snapshot):
    _, _, source, editable = snapshot
    assert deps.files() == {
        "deps/numpy/__init__.py": source,
        "deps/slippi_ai/eval_lib.py": editable,
    }


def test_new_record_is_rejected_before_opening(snapshot):
    _, record, _, _ = snapshot
    with record.open("a", newline="") as out:
        csv.writer(out).writerow(_record("numpy/unknown.py", b"pass"))
    with pytest.raises(ValueError, match="inventory"):
        deps.files()


def test_installed_bytes_must_match_reviewed_record(snapshot):
    _, _, source, _ = snapshot
    source.write_bytes(b"version = 2\n")
    with pytest.raises(ValueError, match="differs from RECORD"):
        deps.files()


def test_editable_sources_are_pinned(snapshot):
    _, _, _, editable = snapshot
    editable.write_bytes(b"changed\n")
    with pytest.raises(ValueError, match="inventory"):
        deps.files()


@pytest.mark.parametrize("index", [1, 2, 3])
def test_linked_inputs_are_rejected(snapshot, index):
    source = snapshot[index]
    moved = source.with_suffix(".elsewhere")
    source.rename(moved)
    source.symlink_to(moved)
    with pytest.raises(ValueError, match="linked"):
        deps.files()


def test_repeated_record_is_rejected(snapshot):
    _, record, source, _ = snapshot
    with record.open("a", newline="") as out:
        csv.writer(out).writerow(_record("numpy/__init__.py", source.read_bytes()))
    with pytest.raises(ValueError, match="duplicate"):
        deps.files()


def test_distribution_and_module_boundaries():
    dist = "numpy-2.5.5"
    for path in ("numpy/../../outside.py", "/numpy/file.py", "numpy/file.pyc",
                 "numpy/boot.pth", "numpy/sitecustomize.py", "numpy/usercustomize.py",
                 "numpy/tests/conftest.py", "numpy/anthropic.py", "numpy/archive.json",
                 "numpy/__editable___finder.py", "torch/__init__.py", "nvidia/libcuda.so",
                 "other.dist-info/METADATA", dist + ".dist-info/direct_url.json"):
        assert not deps._selected(dist, path), path
    assert not deps._selected("torch-1", "torch/__init__.py")
    assert deps._selected(dist, "numpy.libs/libscipy_openblas64.so.1")
    assert deps._selected("scipy-1.18.1", "scipy/stats/_page_trend_test.py")
    assert deps._selected("scipy-1.18.1", "scipy/stats/_bws_test.py")
    assert deps._selected("transformers-4.57.6", "transformers/models/auto/modeling_auto.py")
    assert not deps._selected("transformers-4.57.6", "transformers/models/bert/modeling_bert.py")
    assert deps._selected("onnxruntime-1.32.0", "onnxruntime/capi/libonnxruntime_providers_shared.so")
    assert not deps._selected("onnxruntime-1.32.0", "onnxruntime/capi/libonnxruntime.so.1.32.0")


def test_only_upstream_examples_and_ci_paths_are_allowed():
    home = b"/home/synthetic/"
    rust = "tokenizers/tokenizers.abi3.so"
    deps._check_paths(rust, b"/home/runner/build", home)
    deps._check_paths("_pytest/main.py", b"/home/user/root", home)
    for name, raw in (("app.py", b"/home/user/root"), (rust, b"/home/unexpected/build"),
                      ("_pytest/main.py", home + b"work"), ("app.py", b"C:\\Users\\example")):
        with pytest.raises(ValueError):
            deps._check_paths(name, raw, home)


def _elf(monkeypatch, *, allocated=False, intersects=False):
    raw = bytearray(720)
    struct.pack_into("<16sHHIQQQIHHHHHH", raw, 0, b"\x7fELF", 3, 62, 1, 0, 64, 120,
                     0, 64, 56, 1, 64, 2, 0)
    extent = 528 if intersects else 256
    struct.pack_into("<IIQQQQQQ", raw, 64, 1, 4, 0, 0, 0, extent, extent, 8)
    struct.pack_into("<IIQQQQIIQQ", raw, 120, 0, 3, 0, 0, 360, 24, 0, 0, 1, 0)
    struct.pack_into("<IIQQQQIIQQ", raw, 184, 0, 1, 2 if allocated else 48, 0,
                     480, 128, 0, 0, 1, 0)
    raw[360:375] = b".debug_line_str"
    path = b"/home/synthetic/compiler"
    raw[500:500+len(path)] = path
    original = bytes(raw)
    clean = original.replace(path, b"/offline/build".ljust(len(path), b"/"))
    monkeypatch.setattr(deps, "_UBJSON_SOURCE", hashlib.sha256(original).hexdigest())
    monkeypatch.setattr(deps, "_UBJSON_CLEAN", hashlib.sha256(clean).hexdigest())
    return original, clean


def test_only_unmapped_debug_path_can_change(monkeypatch):
    original, clean = _elf(monkeypatch)
    assert deps._clean_ubjson(original) == clean
    with pytest.raises(ValueError, match="unapproved"):
        deps._clean_ubjson(original[:-1] + b"!")
    with pytest.raises(ValueError, match="unallocated"):
        deps._clean_ubjson(_elf(monkeypatch, allocated=True)[0])
    with pytest.raises(ValueError, match="segment"):
        deps._clean_ubjson(_elf(monkeypatch, intersects=True)[0])


def test_local_derivative_is_repeatable_and_never_replaces_existing_bytes(tmp_path):
    path = deps._stage(tmp_path, b"copy")
    assert path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
    assert deps._stage(tmp_path, b"copy") == path
    with pytest.raises(ValueError, match="different staged"):
        deps._stage(tmp_path, b"different")
    assert path.read_bytes() == b"copy"


def test_staging_rejects_linked_parent(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (tmp_path / "dwm-data").symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="unsafe"):
        deps._stage(tmp_path, b"copy")
    assert not list(other.iterdir())
