"""Synthetic WSL cohort, seal, projection and RAM checks. No simulator or GPU."""
from copy import deepcopy
from pathlib import Path
import subprocess

import pytest

from dwm.farm import costs, profile
from dwm.farm.sites import WSL_GPU, WSL_PROFILE, WSL_SMOKE
from dwm.registry.records import canonical, publication, sha
from test_profile_costs import _data


def _site():
    location = dict(location="WSL", gpu=WSL_GPU, version=1, recovery_sha256=sha("loss"))
    return dict(local_site=location, local_site_sha256=sha(location), code_rev="c" * 64,
                sim_rev="a" * 40, sim_binary_sha=sha("binary"), adapter_rev=sha("adapter"),
                data_sha=sha("data"), env="Linux x86_64 Python 3.12.3")


def _block(exp, cells):
    site = _site()
    for c in cells:
        c.update(seed0=20008 if exp == WSL_SMOKE else 20144, workers=1, lanes=c["n"], exec_mode="sim-tape")
        c["resources"]["gpu"].update(index=0, name=WSL_GPU, total_bytes=12 * 1024**3)
        c["resources"]["rss_budget_bytes"] = (7 if exp == WSL_SMOKE else 4) * 1024**3
    return dict(exp_id=exp, games=sum(c["n"] for c in cells), cells=cells,
                code_rev=site["code_rev"], site=site, site_sha256=sha(site))


@pytest.fixture
def local(isolated, monkeypatch):
    data = _data()
    evidence = {WSL_SMOKE: _block(WSL_SMOKE, data["smoke"]["cells"]),
                WSL_PROFILE: _block(WSL_PROFILE, data["cells"])}
    monkeypatch.setattr(profile, "_verified", lambda exp: deepcopy(evidence[exp]))
    return evidence, isolated["DWM_EXP"] / WSL_PROFILE / "profile.json", isolated["DWM_EXP"] / "F0" / profile.MARKER


def guard(*args):
    script = Path(__file__).resolve().parents[1] / "scripts/mem_guard.sh"
    return subprocess.run(["bash", script, *args], capture_output=True, text=True, timeout=15)


def test_local_profile_costs_and_guard_preserve_cohort(local):
    evidence, path, marker = local
    with pytest.raises(ValueError):
        profile.build(WSL_PROFILE, path.parents[1] / profile.EXP / "profile.json")
    with pytest.raises(ValueError):
        profile.build(WSL_SMOKE, path)
    assert not path.exists() and not marker.exists()
    p = profile.build(WSL_PROFILE, path)
    assert p["exp_id"] == WSL_PROFILE and p["smoke"]["exp_id"] == WSL_SMOKE
    assert p["site"] == p["smoke"]["site"] == _site()
    assert p["site_sha256"] == p["smoke"]["site_sha256"] == sha(_site())
    assert p["max_rss_bytes"] == 4 * 1024**3
    assert p["memory_budget_bytes"] == 6 * 1024**3
    assert marker.read_bytes() == f"{sha(p)}  {WSL_PROFILE}/profile.json\n".encode()
    assert profile.build(WSL_PROFILE, path) == p
    before = path.read_bytes(), path.with_suffix(".sha256").read_bytes(), marker.read_bytes()
    doc = costs.publish(WSL_PROFILE)
    assert doc == costs.publish(WSL_PROFILE)
    assert doc["profile_sha256"] == sha(p) and doc["site_sha256"] == sha(_site())
    assert doc["totals"]["F0a–c"]["games"] == 624
    text = (path.parent / "COSTES_05_08.md").read_text()
    assert all(value in text for value in (WSL_PROFILE, WSL_SMOKE, WSL_GPU, sha(_site())))
    assert before == (path.read_bytes(), path.with_suffix(".sha256").read_bytes(), marker.read_bytes())
    # The host may not have 6 GiB free. Test the calculated value independently.
    assert "required 6.00 GiB" in guard("--auto").stdout
    assert "invalid RSS" in guard("--jobs", "2").stderr
    assert "provisional memory not permitted" in guard("--provisional", "3").stderr
    evidence[WSL_SMOKE]["site"]["env"] = "different Python"
    with pytest.raises(ValueError):
        costs.publish(WSL_PROFILE)


@pytest.mark.parametrize("key", ["inventory_sha256", "worker_rev", "image_sha256", "execution_site",
                                 "sim_binary_source_sha", "bad_recovery", "bad_signature", "bad_gpu"])
def test_wsl_rejects_foreign_or_inconsistent_contract_site(key):
    site = _site()
    assert profile._local_site(site) == site
    if key == "bad_recovery":
        site["local_site"]["recovery_sha256"] = "0" * 63
        site["local_site_sha256"] = sha(site["local_site"])
    elif key == "bad_signature":
        site["local_site_sha256"] = "0" * 64
    elif key == "bad_gpu":
        site["local_site"]["gpu"] = "NVIDIA GeForce RTX 4090"
        site["local_site_sha256"] = sha(site["local_site"])
    else:
        site[key] = None
    with pytest.raises(ValueError):
        profile._local_site(site)


@pytest.mark.parametrize("damage", ["smoke_id", "smoke_gpu", "smoke_total", "device_index", "binary", "sim_rev",
                                    "adapter_rev", "data_sha", "env", "recovery", "site_sha256", "cloud"])
def test_wsl_refuses_mixed_evidence_before_publication(local, damage):
    evidence, path, marker = local
    smoke = evidence[WSL_SMOKE]
    gpu = smoke["cells"][0]["resources"]["gpu"]
    site = smoke["site"]
    if damage == "smoke_id":
        smoke["exp_id"] = "F0-smoke"
    elif damage == "smoke_gpu":
        gpu["name"] = "NVIDIA GeForce RTX 4090"
    elif damage == "smoke_total":
        gpu["total_bytes"] += 1
    elif damage == "device_index":
        gpu["index"] += 1
    elif damage == "site_sha256":
        smoke["site_sha256"] = "1" * 64
    elif damage == "cloud":
        smoke["worker_rev"] = sha("cloud")
    else:
        if damage == "recovery":
            site["local_site"]["recovery_sha256"] = sha("another loss")
            site["local_site_sha256"] = sha(site["local_site"])
        else:
            site["sim_binary_sha" if damage == "binary" else damage] = sha("different")
        smoke["site_sha256"] = sha(site)
    with pytest.raises(ValueError):
        profile.build(WSL_PROFILE, path)
    assert not path.exists() and not marker.exists()


@pytest.mark.parametrize("missing", ["json", "sha256", "both", "marker"])
def test_guard_does_not_replace_a_partial_publication(local, missing):
    _, path, marker = local
    profile.build(WSL_PROFILE, path)
    if missing in ("json", "both"):
        path.unlink()
    if missing in ("sha256", "both"):
        path.with_suffix(".sha256").unlink()
    if missing == "marker":
        marker.unlink()
    for args in (("--auto",), ("--provisional", "3")):
        status = guard(*args)
        assert status.returncode and "required" not in status.stdout
    with pytest.raises(ValueError):
        profile.build(WSL_PROFILE, path)


def test_guard_does_not_downgrade_after_t12(isolated):
    log = isolated["DWM_REG"] / "task_log.jsonl"
    log.write_bytes(canonical(dict(task="T-F0-12", estado="IMPLEMENTED")) + b"\n")
    assert "required 5.00 GiB" in guard("--auto").stdout
    log.write_bytes(canonical(dict(task="T-F0-12", estado="DONE")) + b"\n")
    for args in (("--auto",), ("--provisional", "3")):
        status = guard(*args)
        assert status.returncode and "completed T-F0-12" in status.stderr


def test_guard_rejects_ambiguous_profiles_and_stale_marker(local):
    _, path, marker = local
    p = profile.build(WSL_PROFILE, path)
    marker.write_bytes(profile.marker_bytes(sha("different publication")))
    assert "changed WSL profile marker" in guard("--auto").stderr
    marker.write_bytes(profile.marker_bytes(sha(p)))
    original = path.parents[1] / profile.EXP
    publication(original / "profile.json", b"{}")
    assert "incomplete resource profile" in guard("--auto").stderr
    publication(original / "profile.sha256", f"{sha({})}  profile.json\n".encode())
    assert "conflicting resource profiles" in guard("--auto").stderr


def test_guard_checks_real_site_even_with_matching_hashes(local):
    _, path, marker = local
    p = profile.build(WSL_PROFILE, path)
    p["smoke"]["cells"][0]["resources"]["gpu"]["name"] = "NVIDIA GeForce RTX 4090"
    path.write_bytes(canonical(p))
    path.with_suffix(".sha256").write_bytes(f"{sha(p)}  profile.json\n".encode())
    marker.write_bytes(profile.marker_bytes(sha(p)))
    assert "invalid WSL resource profile" in guard("--auto").stderr
