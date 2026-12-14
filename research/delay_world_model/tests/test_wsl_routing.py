"""Exercise both amended campaigns across the public CLIs and worker guard.

All files are synthetic under pytest's isolated tree. Only the previously
archived custody, the original smoke report and external hardware are mocked.
"""
import os
import sys

import pytest

from dwm.eval import prereg
from dwm.farm import campaign, design, integrity, launch, sites, supervisor
from dwm.registry import access, report
from dwm.registry.records import canonical, publication, sha
from test_launch import ready, _arguments, _finish, _rows, _persist


@pytest.fixture
def local_contract(ready, isolated, monkeypatch):
    sim = campaign.revisions()
    monkeypatch.setattr(sites, "LIBRARY", sim["sim_binary_sha"])
    monkeypatch.setattr(sites, "require_local", lambda _: None)
    witnessed = []
    monkeypatch.setattr(report, "check", witnessed.append)

    def prepare(exp):
        old = sites.origin(exp)
        remote = dict(sim, code_rev="c"*64, execution_site="RunPod-RTX4090", worker_rev="a"*64,
                      sim_binary_sha="d"*64, sim_binary_source_sha=sites.LIBRARY,
                      inventory_sha256="b"*64, image_sha256="e"*64)
        origin = campaign.construct(old, {}, campaign.Inventory(), remote)
        integrity.sealed(integrity.experiment(old), "contract.sha256", {"contract.json": canonical(origin)})
        root, contract = ready(exp)
        assert witnessed == ([sites.WSL_SMOKE] if exp == sites.WSL_PROFILE else [])
        assert campaign.load_contract(exp) == contract
        prereg.verify(exp)
        return root, contract
    return prepare


@pytest.mark.parametrize("exp", sites.LOCAL_TECHNICAL)
def test_build_status_and_worker_accept_same_sealed_id(exp, local_contract, monkeypatch, capsys, fake_results):
    root, contract = local_contract(exp)
    assert exp not in design.IDS
    monkeypatch.setattr(sys, "argv", ["campaign", "build", "--exp", exp])
    campaign.main()
    monkeypatch.setattr(sys, "argv", ["supervisor", "status", "--exp", exp, "--state-only"])
    supervisor.main()
    assert capsys.readouterr().out.splitlines()[-1] == "new"
    assert not root.exists()
    seen = []

    def worker(path, cell, attempt):
        publication(path / "worker.pid", f"{os.getpid()}\n".encode())
        ctx = launch.guard(**_arguments(cell, path))
        assert not ctx.technical and ctx.cell == cell and ctx.out == path
        assert ctx.cell_id == sha(cell) and ctx.attempt_id == attempt == 1
        if cell["rival_id"] == "plat":
            profile = integrity.strict_json((access.registry() / "rivals.json").read_bytes())["plat"]["profile"]
            seats = [(i, 2-i%2 if ctx.policy_side == "a" else 1+i%2) for i in range(cell["games"])]
            launch.check_rival(ctx, delay=cell["rival_delay"], profile=profile, seed=cell["seed0"], seats=seats)
        else:
            launch.check_rival(ctx, delay=cell["rival_delay"])
        rows = _rows(fake_results, ctx)
        _persist(path, rows)
        _finish(ctx, rows)
        assert integrity.complete(path, cell)
        seen.append(ctx.cell_id)
        return 0

    supervisor.run_cells(root, contract, 1, worker)
    assert sorted(seen) == sorted(contract["cells"])
    supervisor.main()
    assert capsys.readouterr().out.splitlines()[-1] == "complete"
    monkeypatch.setattr(sys, "argv", ["supervisor", "verify", "--exp", exp])
    supervisor.main()
    assert capsys.readouterr().out.splitlines()[-1] == f"verified {len(seen)} cells"


@pytest.mark.parametrize("exp", sites.LOCAL_TECHNICAL)
def test_worker_reaches_ownership_validation_only_for_registered_id(exp, isolated, monkeypatch):
    class Owned(Exception):
        pass

    def stop(path):
        raise Owned

    monkeypatch.setattr(launch, "_owned", stop)
    for name in (exp, exp + "-other"):
        path = supervisor.attempt_path(supervisor.run_root(name), "b"*64, 1)
        path.mkdir(parents=True)
        if name == exp:
            with pytest.raises(Owned):
                launch._attempt(path, path / "manifest.json")
        else:
            with pytest.raises(ValueError, match="unregistered campaign path"):
                launch._attempt(path, path / "manifest.json")


@pytest.mark.parametrize("module,command", [(campaign, "build"), (supervisor, "status")])
def test_unregistered_cli_still_refused(module, command, isolated, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["program", command, "--exp", sites.WSL_PROFILE + "-other"])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
