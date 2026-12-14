"""Offline T12 dependencies for CPython 3.12, Linux x86-64.

The image supplies PyTorch and its CUDA stack. Both brains put SESSION/deps
first on PYTHONPATH. No pip, editable installs, site startup scripts or remote
model lookups are needed. Keep DWM_EXTRA_PYTHONPATH set for the Phillip child.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import os
from pathlib import Path
import re
import struct
import tempfile


_FAYNT = """
absl_py-2.5.1 attrs-26.1.0 certifi-2026.11.20 charset_normalizer-3.5.3
dm_tree-0.1.10 fancyflags-1.2 filelock-4.5.1 fsspec-2026.9.0
huggingface_hub-0.36.2 idna-3.22 iniconfig-2.3.1 jinja2-3.1.6 markupsafe-3.0.4
melee-0.47.6 numpy-2.5.5 packaging-26.4 pluggy-1.7.0 portpicker-1.6.0
psutil-7.2.2 py_ubjson-0.16.1 pyarrow-26.0.1 pyenet_vladfi-1.3.20
pygments-2.21.0 pytest-9.2.0 pyyaml-6.0.4 regex-2026.12.10 requests-2.34.2
safetensors-0.8.0 slippi_ai-0.2.0 tokenizers-0.22.2 tqdm-4.70.1
transformers-4.57.6 typing_extensions-4.16.0 urllib3-2.8.0 wrapt-2.5.2
""".split()
_PLAT = "flatbuffers-26.12.11 onnxruntime-1.32.0 protobuf-7.37.0".split()
_SCIPY = ["scipy-1.18.1"]
_SITE = ".venv/lib/python3.12/site-packages"
_SLIPPI = {
    "slippi_ai": """action_space/custom_v1 agents controller_heads controller_lib
        data datasets dolphin eval_lib flag_utils mirror models nametags observations
        onnx_policies paths policies reward saving shared_arrays types utils winml""".split(),
    "slippi_db": "parse_libmelee parsing_utils player_ratings utils".split(),
}
_ABI = ".cpython-312-x86_64-linux-gnu.so"
_UBJSON = "_ubjson" + _ABI
_ROOTS = {
    "absl_py": {"absl"}, "attrs": {"attr", "attrs"}, "dm_tree": {"tree"},
    "numpy": {"numpy", "numpy.libs"}, "portpicker": {"portpicker.py"},
    "protobuf": {"google"}, "py_ubjson": {"ubjson", _UBJSON},
    "pyenet_vladfi": {"enet" + _ABI}, "pytest": {"_pytest", "pytest", "py.py"},
    "pyyaml": {"yaml", "_yaml"}, "scipy": {"scipy", "scipy.libs"},
    "slippi_ai": set(), "typing_extensions": {"typing_extensions.py"},
}
_ARROW = {
    "__init__.py", "_generated_version.py", "util.py", "types.py", "ipc.py",
    "fs.py", "parquet/__init__.py", "parquet/core.py",
    *(name + _ABI for name in ("lib", "_fs", "_parquet")),
    *(name + ".so.2600" for name in (
        "libarrow", "libarrow_acero", "libarrow_compute", "libarrow_dataset",
        "libarrow_python", "libarrow_substrait", "libparquet")),
}
_ORT = {
    "__init__.py", "LICENSE", "ThirdPartyNotices.txt", "capi/__init__.py",
    "capi/_ld_preload.py", "capi/_pybind_state.py", "capi/build_and_package_info.py",
    "capi/onnxruntime_validation.py", "capi/onnxruntime_inference_collection.py",
    "capi/libonnxruntime_providers_shared.so", "capi/onnxruntime_pybind11_state" + _ABI,
}

# Approved path strings in upstream examples. Their exact bytes are pinned by
# the input inventory below. Rust wheels also contain public CI build paths.
_EXAMPLES = {
    "charset_normalizer-3.5.3.dist-info/METADATA", "huggingface_hub-0.36.2.dist-info/METADATA",
    "huggingface_hub/utils/_cache_assets.py", "huggingface_hub/utils/_cache_manager.py",
    "numpy/lib/_datasource.py", "psutil-7.2.2.dist-info/METADATA", "_pytest/assertion/rewrite.py",
    "_pytest/main.py", "scipy/integrate/_quadpack_py.py",
}
_RUST = {"safetensors/_safetensors_rust.abi3.so", "tokenizers/tokenizers.abi3.so"}
_INPUT_SHA = "dec1160f1dbb7b2d0e4bf67ffb2c3bfb9c06841dcc9fff7a272fb069bff2a99c"
_UBJSON_SOURCE = "a6f52164d3e265ce9e8a88e20152440384ffa60c618758ce6c5a046ff9a16d16"
_UBJSON_CLEAN = "25c9ca8292596b19c5403e1cc78ea24dc82ff026fe451e45a47a4cb00b992640"


def _selected(dist, name):
    """Reduce installed RECORDs to importable runtime modules and licenses."""
    if dist not in _FAYNT and dist not in _PLAT and dist not in _SCIPY:
        return False
    parts = name.split("/")
    if any(not re.fullmatch(r"[a-zA-Z0-9_+@,=-][a-zA-Z0-9_+.@,=-]*", p) or
           p in {"test", "tests", "testdata", "__pycache__", "benchmarks"} or
           "anthropic" in p.lower() or p.startswith("__editable__") for p in parts):
        return False
    root, _, tail = name.partition("/")
    leaf = parts[-1]
    if root.endswith(".dist-info"):
        return root == dist + ".dist-info" and (
            tail in {"METADATA", "WHEEL", "LICENSE", "LICENSE.txt"} or
            tail.startswith("licenses/") and leaf.startswith(
                ("LICENSE", "LICENCE", "NOTICE", "COPYING", "dragon4_LICENSE")))
    package = dist.split("-", 1)[0]
    if root not in _ROOTS.get(package, {package}):
        return False
    if leaf in {"sitecustomize.py", "usercustomize.py", "conftest.py", "testing_utils.py"}:
        return False
    # scipy.stats exports both statistical procedures directly.
    if name in {"scipy/stats/_page_trend_test.py", "scipy/stats/_bws_test.py"}:
        return True
    if leaf.startswith(("test_", "_test_")) or leaf.endswith("_test.py"):
        return False
    if root == "pyarrow":
        return tail in _ARROW
    if root == "onnxruntime":
        return tail in _ORT
    if root == "melee" and tail in {"actiondata.csv", "characterdata.csv", "framedata.csv"}:
        return True
    if root == "transformers":
        if tail.startswith("models/"):
            return tail == "models/__init__.py" or tail.startswith("models/auto/") and leaf.endswith(".py")
        if tail.startswith(("commands/", "onnx/", "pipelines/", "sagemaker/", "kernels/")):
            return False
    if root == "huggingface_hub" and tail.startswith(("cli/", "inference/", "commands/")):
        return tail in {"commands/__init__.py", "commands/_cli_utils.py"}
    if root == "scipy" and tail.startswith(
            ("cluster/", "datasets/", "differentiate/", "fftpack/", "io/", "odr/", "signal/")):
        return False
    if root == "numpy" and tail.startswith(("_pyinstaller/", "doc/")):
        return False
    if leaf.split(".")[0].endswith(("_tests", "_ctest", "_cytest")):
        return False
    return leaf.endswith(".py") or bool(re.fullmatch(r".+\.so(?:\.\d+)*", leaf))


def _regular(path):
    if not path.is_file() or path.resolve(strict=True) != path:
        raise ValueError(f"linked or missing dependency {path.name}")
    return path


def _plan(g):
    vendor = g / "melee-llm/vendor"
    slippi = vendor / "slippi-ai"
    plan = {}
    for root, dists in ((vendor / "Faynt-Tournament" / _SITE, _FAYNT),
                        (slippi / _SITE, _PLAT), (g / "dwm-deps", _SCIPY)):
        for dist in dists:
            record = _regular(root / (dist + ".dist-info/RECORD"))
            with record.open(encoding="utf-8", newline="") as src:
                for name, digest, size in csv.reader(src, strict=True):
                    if not _selected(dist, name):
                        continue
                    if name in plan or not re.fullmatch(r"sha256=[A-Za-z0-9_-]{43}", digest):
                        raise ValueError("duplicate or unpinned dependency")
                    digest = base64.urlsafe_b64decode(digest[7:] + "=").hex()
                    plan[name] = (root / name, digest, int(size))
    for package, modules in _SLIPPI.items():
        for module in modules:
            name = package + "/" + module + ".py"
            if name in plan:
                raise ValueError("ambiguous editable module")
            path = _regular(slippi / name)
            plan[name] = (path, hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size)
    return plan


def _fingerprint(plan):
    material = "".join(f"{key} {digest} {size}\n" for key, (_, digest, size) in sorted(plan.items()))
    return hashlib.sha256(material.encode("ascii")).hexdigest()


def _clean_ubjson(raw):
    """Replace a local build directory in DWARF. No byte in any ELF segment changes."""
    if hashlib.sha256(raw).hexdigest() != _UBJSON_SOURCE:
        raise ValueError("unapproved py-ubjson binary")
    _, _, _, _, _, ph, sh, _, _, ps, pn, ss, sn, names = struct.unpack_from(
        "<16sHHIQQQIHHHHHH", raw)
    sections = [struct.unpack_from("<IIQQQQIIQQ", raw, sh + ss*i) for i in range(sn)]
    start = raw.index(b"/home/")
    end = raw.index(b"\0", start)
    for name, kind, flags, _, offset, size, *_ in sections:
        if kind == 1 and not flags & 2 and offset <= start < end < offset + size:
            if raw.startswith(b".debug_line_str\0", sections[names][4] + name):
                break
    else:
        raise ValueError("expected an unallocated .debug_line_str entry")
    for i in range(pn):
        _, _, offset, _, _, size, _, _ = struct.unpack_from("<IIQQQQQQ", raw, ph + ps*i)
        if offset < end and start < offset + size:
            raise ValueError("debug path intersects an ELF segment")
    out = raw[:start] + b"/offline/build".ljust(end - start, b"/") + raw[end:]
    if hashlib.sha256(out).hexdigest() != _UBJSON_CLEAN:
        raise ValueError("unexpected py-ubjson derivative")
    return out


def _stage(g, data):
    root = g
    for part in ("dwm-data", "technical", "runtime12", _UBJSON_CLEAN):
        root = root / part
        root.mkdir(exist_ok=True, mode=0o700)
        if not root.is_dir() or root.resolve(strict=True) != root:
            raise ValueError("unsafe dependency staging directory")
    target = root / _UBJSON
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=root) as tmp:
            tmp.write(data)
            tmp.flush()
            try:
                os.link(tmp.name, target)
            except FileExistsError:
                pass
    if _regular(target).read_bytes() != data:
        raise ValueError("different staged py-ubjson")
    return target


def _check_paths(name, data, home):
    if home in data or b"/mnt/c/Users/" in data or b"\\Users\\" in data:
        raise ValueError("personal path in dependency " + name)
    if name in _RUST:
        data = data.replace(b"/home/runner/", b"")
    if name not in _EXAMPLES and (b"/home/" in data or b"/Users/" in data):
        raise ValueError("unexpected home directory in " + name)


def files() -> dict[str, Path]:
    """Return local sources keyed by archive name. The host supplies G."""
    g = Path(os.environ["G"])
    if g.name != "melee-farm" or not g.is_absolute() or g.resolve(strict=True) != g:
        raise ValueError("invalid dependency root")
    plan = _plan(g)
    if _fingerprint(plan) != _INPUT_SHA:
        raise ValueError("T12 dependency inventory differs from the reviewed snapshot")
    result = {}
    for name, (source, digest, size) in sorted(plan.items()):
        raw = _regular(source).read_bytes()
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("dependency differs from RECORD " + name)
        if name == _UBJSON:
            raw = _clean_ubjson(raw)
            source = _stage(g, raw)
        _check_paths(name, raw, os.fsencode(g.parent) + b"/")
        result["deps/" + name] = source
    return result
