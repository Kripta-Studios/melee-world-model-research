"""Synthetic checks of the provisional report gate. No replays or trained checkpoints."""
import sys

import pytest

from dwm.registry import access, report, report_f1 as gate
from dwm.registry.records import append, canonical, file_sha, sha


TEXT = """# Diagnóstico sin selección
La elección corresponde a T-F2-09a.
## variants · Modelos
runs.json contiene las variantes.
## hashes
manifest.json conserva las huellas.
## probes
probes.json contiene las sondas.
## perm_obs
perm_obs.json es compatible con la hipótesis. Se aplaza M-PERM sintético.
## gym:replays
gym.json contiene los resultados.
## Qué no se pudo verificar
gym:simtraj pendiente
gym:bank pendiente
"""


@pytest.fixture
def ready(isolated):
    reg = isolated["DWM_REG"]
    for task in gate.TASKS:
        append(reg/"task_log.jsonl", dict(task=task, estado="DONE"))
    for resource in ("train", "val_a", "rpar_train", "rpar_val_a"):
        access.log_read(resource, "F1")
    root = isolated["DWM_EXP"]/"F1"
    root.mkdir()
    (root/"REPORT.md").write_text(TEXT, encoding="utf-8")
    (root/"perm_obs.json").write_bytes(canonical(dict(lags=[1, 2, 4, 8, 16], split="val_a")))
    return root


def test_trusted_workspace_alias_is_distinct_from_an_artifact_link(ready, tmp_path):
    link = tmp_path/"workspace"
    link.symlink_to(ready.parent, target_is_directory=True)
    assert gate.audit_files(link/"F1") == gate.audit_files(ready)
    alias = ready.parent/"F1_alias"
    alias.symlink_to(ready, target_is_directory=True)
    with pytest.raises(ValueError, match="foreign"):
        gate.audit_files(alias)
    (ready/"aliased.json").symlink_to(ready/"perm_obs.json")
    with pytest.raises(ValueError, match="foreign"):
        gate.audit_files(link/"F1")


def test_cli_seal_and_recheck(ready, monkeypatch):
    from dwm.registry import report_f1_evidence as evidence
    monkeypatch.setattr(evidence, "verify", lambda root: ({"toy": {"seed": 1}}, {"toy": sha(1)}))
    args = ["report", "check", "--exp", "F1", "--require", "variants,hashes,probes,perm_obs,gym:replays",
            "--pending", "gym:simtraj,gym:bank", "--no-held"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(FileNotFoundError):
        report.main()
    monkeypatch.setattr(sys, "argv", [*args, "--write-manifest"])
    report.main()
    digest = file_sha(ready/"manifest.json")
    report.main()
    assert (ready/"manifest.json.sha256").read_text().strip() == digest
    monkeypatch.setattr(sys, "argv", args)
    report.main()
    (ready/"REPORT.md").write_text(TEXT+"\nAnexo nuevo\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        report.main()
    with pytest.raises(ValueError, match="replace"):
        report.check("F1", write_manifest=True)
    assert file_sha(ready/"manifest.json") == digest


@pytest.mark.parametrize("removed", ["## variants", "sin selección", "T-F2-09a",
                                     "gym:bank pendiente", "gym:simtraj pendiente", "probes.json"])
def test_missing_disclosure(removed):
    gate.sections(TEXT)
    with pytest.raises(ValueError):
        gate.sections(TEXT.replace(removed, ""))


def test_latest_dependency_wins(ready):
    append(access.registry()/"task_log.jsonl", dict(task="T-F1-06", estado="BLOCKED"))
    with pytest.raises(ValueError, match="T-F1-06"):
        gate.access_audit()


@pytest.mark.parametrize("resource", ["val_b", "rpar_val", "V_b", "D_HELD", "independent", "reserved_rival"])
def test_access_not_retroactively_allowed(ready, resource):
    for stop in ("STOP-5", "STOP-B", "STOP-10"):
        append(access.access_log(), dict(event="open", stop=stop))
    access.log_read(resource, "F6-1")
    gate.access_audit()
    access.log_read(resource, "T-F1-04")
    with pytest.raises(access.AccessDenied):
        gate.access_audit()


@pytest.mark.parametrize("extra", [{"D": 3}, {"by_delay": {"8": {}}}, {"delays": [1, 18]},
                                   {"split": "val_b"}, {"dataset": "rpar_val"}])
def test_unreported_extra_measurements(ready, extra):
    gate.audit_files(ready)
    (ready/"supplement.json").write_bytes(canonical({"results": [extra]}))
    with pytest.raises(access.AccessDenied):
        gate.audit_files(ready)


def test_cohort_by_identity(ready):
    from dwm.registry import report_f1_evidence as evidence
    from dwm.data.leak import partition
    ids = [f"{i:040x}" for i in range(256)]
    train, held = (next(x for x in ids if partition(x) == split) for split in ("train", "val_b"))
    meta = dict(split="rpar_train", games=1, observations=32, anchors=16, game_sha1=[train])
    evidence.cohort(meta, "rpar_train", 1)
    with pytest.raises(ValueError):
        evidence.cohort(dict(meta, game_sha1=[held]), "rpar_train", 1)
    access.log_read("rpar_train", "F1", game_sha=held)
    with pytest.raises(access.AccessDenied):
        gate.access_audit()


def test_gym_snapshot_binding():
    from dwm.registry import report_f1_evidence as evidence
    enc, checkpoint, config, bundle = map(sha, ("encoder", "checkpoint", "config", "bundle"))
    variant = dict(kind="frame", seed=0, config_sha256=config,
                   snapshots={"500": dict(step=500, sha256=checkpoint, encoder_sha256=enc)})
    probes = {"models": {"toy": {"encoder_sha256": sha("final")}}}
    identity = dict(kind="frame", original=None, encoder_sha256=enc, predictor_sha256=None, horizon=None)
    receipts = {rep: {head: dict(source="F1-4", sha256=bundle, key=[enc, rep, head])
                      for head in evidence.HEADS} for rep in evidence.REPS}
    row = dict(seed=0, data_step=500, checkpoint_sha256=checkpoint, encoder_sha256=enc,
               config_sha256=config, predictor_sha256=None, readouts=receipts,
               representations={"z_post": {"smoothness": {"native": None}}},
               evaluation_key=sha(dict(context={}, identity=identity)))

    def check(**overrides):
        evidence.gym_entry("toy", "500", dict(row, **overrides), variant, {}, probes, {}, {enc: bundle})

    check()
    for change in (dict(data_step=0), dict(checkpoint_sha256=sha("other")), dict(encoder_sha256=checkpoint),
                   dict(seed=1), dict(readouts={}), dict(evaluation_key=sha(0)), dict(predictor_sha256=enc)):
        with pytest.raises(ValueError):
            check(**change)


def test_paired_initials_and_probe_endpoint():
    from dwm.registry import report_f1_evidence as evidence
    m = {"runs": {}, "optimization_steps": 5000}
    p = {"controls": {"l0_s1": "rnd_l0_s0", "rnd_l0_s0": "rnd_l0_s0"}, "models": {}}
    for name in evidence.BASE:
        trained = name == "l0_s1"
        p["models"][name] = dict(trained=trained, config_sha256=evidence.probes.L0_CONFIG,
                                 checkpoint_sha256=evidence.probes.L0_SHA if trained else None,
                                 seed=int(trained), kind="prereg", step=int(trained), encoder_sha256=sha(name))
    for name in ("inv_s0", "noinv_s0"):
        p["controls"][name] = "rnd128_s0"
        p["models"][name] = dict(trained=True, config_sha256=sha("cfg"), checkpoint_sha256=sha(name),
                                 seed=0, kind="frame", step=5000, encoder_sha256=sha(name),
                                 latent_dim=128, control="rnd128_s0")
        snaps = {step: dict(encoder_sha256=sha("init" if step == "0" else name), sha256=sha(name),
                            step=5000 if step == "final" else int(step)) for step in evidence.gym.STEPS}
        m["runs"][name] = dict(snapshots=snaps, seed=0, control=False, updates=5000, config_sha256=sha("cfg"))
    assert len(evidence.endpoints(m, p)) == 4
    snaps["0"]["encoder_sha256"] = sha("other")
    with pytest.raises(ValueError, match="unpaired"):
        evidence.endpoints(m, p)
    snaps["0"]["encoder_sha256"] = sha("init")
    snaps["final"]["sha256"] = sha("wrong")
    with pytest.raises(ValueError, match="endpoint"):
        evidence.endpoints(m, p)
