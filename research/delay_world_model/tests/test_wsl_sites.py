"""Admission and identity checks for the WSL1 technical experiments."""
from copy import deepcopy
import pytest

from dwm.eval import prereg
from dwm.farm import campaign, design, sites, integrity, technical
from dwm.registry import access, gates, report
from dwm.registry.records import sha
from conftest import ToyInventory


def both(exp, monkeypatch):
    monkeypatch.setattr(sites, "require_local", lambda _: None)
    rev = dict(code_rev="c"*64, sim_rev="b"*40, adapter_rev="a"*64,
               sim_binary_sha=sites.LIBRARY, data_sha="1"*64, env="Linux x86_64 Python 3.12.3")
    local = campaign.construct(exp, {}, ToyInventory(), rev)
    remote = dict(rev, code_rev="2"*64, execution_site="RunPod-RTX4090", worker_rev="3"*64,
                  sim_binary_sha="4"*64, sim_binary_source_sha=sites.LIBRARY,
                  image_sha256="5"*64, inventory_sha256="6"*64)
    old = campaign.construct(sites.origin(exp), {}, ToyInventory(), remote)
    return local, old


@pytest.mark.parametrize("exp,size,n,seed", [(sites.WSL_SMOKE, 8, 1, 20008), (sites.WSL_PROFILE, 336, 7, 20144)])
def test_site_design_and_gate_list(exp, size, n, seed, monkeypatch):
    local, old = both(exp, monkeypatch)
    assert local["exp_id"] == local["pair_group"] == exp
    assert len(local["cells"]) == n and not set(old["cells"]) & set(local["cells"])
    assert design.design(exp) == design.design(sites.origin(exp))
    assert design.seed_group(exp) == sites.origin(exp) and design.pair_group(exp) == exp
    assert gates.required(exp) == gates.PROFILE and technical.TECHNICAL[exp] == size
    assert exp in report._TECHNICAL and exp in access.PHASE_STOPS
    for cell in local["cells"].values():
        assert cell["seed0"] == seed and cell["games"] * n == size and cell["seed_group"] == sites.origin(exp)
        assert not sites.CLOUD_FIELDS.intersection(cell)
        assert cell["local_site"] == sites.location() and cell["local_site_sha256"] == sha(sites.location())
    sites.compare_design(local, old)
    plan = prereg.specification(local, {})
    assert plan["games"] == size and plan["no_peeking"] and not plan["contrasts"]
    assert plan["analysis_inputs"] == {exp: sha(local)}
    with pytest.raises(ValueError):
        campaign.construct(exp, {"n_seeds": 5}, ToyInventory(), {})
    with pytest.raises(ValueError):
        campaign.construct(exp, {}, ToyInventory(), {"execution_site": "RunPod-RTX4090"})


@pytest.mark.parametrize("name,bad", [("rival_sha", "e"*64), ("rng", {}), ("stages", []), ("design_D", 5),
                                      ("own", 0), ("telemetry", False), ("local_site_sha256", "9"*64),
                                      ("local_site", {}), ("execution_site", "local"), ("sim_binary_sha", "0"*64),
                                      ("module_sha", {}), ("adapter_rev", "0"*64), ("seed0", 20145)])
def test_equivalence_rejects_rehashed_substitutions(monkeypatch, name, bad):
    local, old = both(sites.WSL_PROFILE, monkeypatch)
    _, cell = local["cells"].popitem()
    cell[name] = bad
    local["cells"][sha(cell)] = cell
    with pytest.raises(ValueError):
        sites.compare_design(local, old)


@pytest.mark.parametrize("key", ["DWM_CLOUD_WORKER", "DWM_CLOUD_CONTEXT", "DWM_CLOUD_QUEUE",
                                 "DWM_PLACEMENT_SHA", "DWM_RUNTIME_SHA"])
def test_worker_context_rejected_before_io(isolated, monkeypatch, key):
    monkeypatch.setenv(key, "untrusted")
    with pytest.raises(ValueError, match="cloud execution"):
        sites.require_local(sites.WSL_PROFILE)


def test_missing_loss_and_wrong_binary(isolated, monkeypatch):
    sim = isolated["G"] / "sim"
    src = sim / "build/melee_core/python-release/libmelee_core.so"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"synthetic")
    monkeypatch.setenv("MELEE_SIM", str(sim))
    monkeypatch.delenv("MSL_CORE_LIBRARY", raising=False)
    with pytest.raises(ValueError, match="original simulation"):
        sites.require_local(sites.WSL_SMOKE)
    monkeypatch.setattr(sites, "LIBRARY", sites.file_sha(src))
    with pytest.raises(ValueError, match="missing seal"):
        sites.require_local(sites.WSL_SMOKE)
    with pytest.raises(ValueError):
        integrity.validate_cell(dict(exp_id="F0a", local_site="not admitted"))
    with pytest.raises(ValueError):
        design.design("F0-profile-WSL2")


def test_cross_profile_pairing_forbidden(monkeypatch):
    new_a, old_a = both(sites.WSL_SMOKE, monkeypatch)
    new_b, old_b = both(sites.WSL_PROFILE, monkeypatch)
    for x, y in ((new_a, old_b), (new_b, old_a), (old_b, new_b), (new_a, new_a)):
        with pytest.raises(ValueError):
            sites.compare_design(x, y)
    short = deepcopy(new_b)
    short["cells"].popitem()
    with pytest.raises(ValueError, match="coverage"):
        sites.compare_design(short, old_b)
