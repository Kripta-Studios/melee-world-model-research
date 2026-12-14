"""Independent replay coverage, model identity and readout audit for T-F1-06."""
from pathlib import Path
import csv
import io
import math
import os

from dwm.eval.gym_schema import validate
from dwm.eval.probes import publish_once
from dwm.registry import access
from dwm.registry.records import file_sha, sha
from dwm.train.matrix_source import sealed

STEPS = ("0", "500", "1000", "2000", "4000", "final")
REPS = ("h_pre", "z_post")
HEADS = ("linear", "mlp")


def identical(actual, expected):
    if actual is None or expected is None:
        assert actual is expected
    else:
        assert math.isclose(actual, expected, abs_tol=1e-6, rel_tol=1e-6), (actual, expected)


def inspect_axes(axes, base, lines, forecasts):
    assert set(axes) == {"information", "intensity", "smoothness", "alignment", "plausibility"}
    intens = axes["intensity"]
    nearest = axes["plausibility"]["nearest"]
    align = axes["alignment"]
    assert nearest["reference_n"] == 1024 and nearest["n"] == 4096
    assert nearest["train_games"] == nearest["reference_games"] == 512
    assert nearest["train_n"] == 16384
    assert nearest["fraction_outside"] == nearest["outside"]/4096
    assert align["pairs"] == 2048 and not align["zero_scale"]
    for field in ("physical", "buttons", "main_stick"):
        assert -1 <= align[field] <= 1
    pcs = intens["pca"]
    assert pcs["90"]["metadata"]["components"] <= pcs["99"]["metadata"]["components"]
    for name in ("90", "99"):
        meta = pcs[name]["metadata"]
        assert meta["retained"] >= int(name)/100 and 1 <= meta["components"] <= meta["width"]
    for row in intens["sensitivity"].values():
        assert row["n"] == 4096 and 0 <= row["unchanged"] <= 4096
        identical(row["relative"], row["absolute"]/row["scale"] if row["scale"] else None)
    for head in HEADS:
        for role in ("own", "opponent"):
            key = "action/"+role
            acc = lambda store: store[head][key]["accuracy"]
            phase = intens["sensitivity"]["action_frame/"+role]
            facing = intens["sensitivity"]["facing/"+role]
            lines.writerow([*base, head, role, acc(axes["information"]),
                    pcs["90"]["metadata"]["components"], acc(pcs["90"]["readouts"]),
                    pcs["99"]["metadata"]["components"], acc(pcs["99"]["readouts"]),
                    acc(intens["noise"]["readouts"]), phase["absolute"], phase["relative"],
                    facing["absolute"], facing["relative"], align["physical"], align["buttons"],
                    align["main_stick"], nearest["p95"], nearest["fraction_outside"]])
            smooth = axes["smoothness"]
            methods = [("ridge", int(h), record) for h, record in smooth["ridge"].items()]
            if smooth["native"] is not None:
                methods.append(("native", smooth["native"]["horizon"], smooth["native"]))
            for method, horizon, record in methods:
                report = record["readouts"][head]
                row = [*base, head, role, method, horizon, record["latent"]["persistence_mse"],
                       record["latent"]["imagined_mse"]]
                for field, score in (("action", "accuracy"), ("pos_x", "rmse"), ("pos_y", "rmse")):
                    v = report[field+"/"+role]
                    row.extend(v[c][score] for c in ("observed", "imagined", "persistence", "kinematics"))
                    if field == "action":
                        identical(v["persistence"]["accuracy"], v["kinematics"]["accuracy"])
                forecasts.writerow(row)


def audit(exp):
    for split in ("rpar_train", "val_a"):
        access.require(split, phase="F1")
    if not access.done("T-F1-04"):
        raise ValueError("matrix missing")
    m, p, r, provider, study = [sealed(exp/(s+".json")) for s in
                               ("runs", "probes", "probes.readouts", "gym_provider", "gym")]
    validate(study)
    ctx = study["context"]
    assert ctx["runs_sha256"] == sha(m) and ctx["probes_sha256"] == sha(p)
    assert ctx["provider_sha256"] == sha(provider) and ctx["readouts_sha256"] == sha(r)
    assert ctx["code_rev"] == study["code_rev"] and study["phase"] == "F1"
    parts = study["distributions"]
    assert [parts[k]["status"] for k in ("replays","simtraj","bank")] == ["done", "pending", "pending"]
    section = parts["replays"]
    assert section["train"] == p["train"] and section["validation"] == p["validation"]
    assert section["policy"]["anchors"] == 4096 and section["policy"]["sampling"] is False
    assert sha(section["protocol"]) == ctx["protocol_sha256"]
    assert section["protocol"]["selection"] == "none"
    data = section["measurements"]
    assert set(data) == set(p["models"]) == set(m["runs"]) | {"l0_s1","rnd_l0_s0"}
    table, future = io.StringIO(), io.StringIO()
    lines, forecasts = [csv.writer(f, delimiter="\t", lineterminator="\n") for f in (table, future)]
    base = ["name", "step", "representation", "head", "role"]
    lines.writerow(base+["accuracy","components90","accuracy90","components99","accuracy99","accuracy_noise",
                         "phase_abs","phase_rel","facing_abs","facing_rel","rho_physics","rho_buttons",
                         "rho_main_stick","p95_train","outside"])
    forecasts.writerow(base+["method","horizon","mse_persistence","mse_forecast"]+
                    [f+"_"+c for f in ("action_accuracy","x_rmse","y_rmse")
                     for c in ("observed","imagined","persistence","kinematics")])
    count, end_checks, native, visited = 0, 0, 0, set()
    cache = Path(os.environ["DWM_CKPT"])/"gym"/sha(ctx)
    policy_sha = sha(section["policy"])
    peak_ram, peak_gpu, seconds = 0, 0, 0.
    for name, entries in sorted(data.items()):
        for step in (STEPS if name in m["runs"] else ["final"]):
            e = entries[step]
            digest = e["encoder_sha256"]
            count += 1
            if name in m["runs"]:
                original = m["runs"][name]
                item = original["snapshots"]["final" if step == "final" else "step_"+step]
                assert digest == item["encoder_sha256"]
                assert e["checkpoint_sha256"] == item["sha256"]
                assert e["seed"] == original["seed"] and e["data_step"] == item["step"]
            if step == "final":
                assert digest == r["context"]["model_sha256"][name]
            key = e["evaluation_key"]
            receipt = sealed(cache/(key+".json"))
            assert receipt["context"] == dict(ctx, policy_sha256=policy_sha)
            assert receipt["identity"]["encoder_sha256"] == digest
            assert receipt["identity"]["predictor_sha256"] == e["predictor_sha256"]
            assert receipt["result"] == {k: e[k] for k in ("representations","readouts")}
            if key not in visited:
                stats = receipt["measured"]
                seconds += stats["elapsed"]
                peak_ram = max(peak_ram, stats["max_rss_bytes"])
                peak_gpu = max(peak_gpu, stats["allocated_bytes"])
                visited.add(key)
            for rep in REPS:
                axes = e["representations"][rep]
                inspect_axes(axes, [name, step, rep], lines, forecasts)
                native += int(axes["smoothness"]["native"] is not None)
                for head in HEADS:
                    proof = e["readouts"][rep][head]
                    if proof["source"] == "F1-3":
                        assert proof["sha256"] == r["heads"]["/".join([name,rep,head])]["sha256"]
                        assert r["context"]["model_sha256"][name] == digest
                    else:
                        assert proof["source"] == "F1-4" and proof["key"] == [digest,rep,head]
                        assert proof["sha256"] == provider["info"]["files"][provider["index"][digest]]["sha256"]
                    if step == "final":
                        for pair, row in axes["information"][head].items():
                            field, role = pair.split("/")
                            stats = p["table"]["/".join((name,rep,head,role,field))]["scores"]
                            for k, score in stats.items():
                                identical(row[k], score["value"])
                            end_checks += 1
        if name in ("rnd64_s0", "rnd128_s0"):
            assert len({v["evaluation_key"] for v in entries.values()}) == 1
    # 14 learned models minus sup64 at each of the six measured steps.
    assert (count, end_checks, native) == (98, 2160, 78)
    assert len(table.getvalue().splitlines()) == 785
    assert len(future.getvalue().splitlines()) == 1+784*5+78*4
    for name, data in (("GIMNASIO.tsv",table), ("GIMNASIO_FUTUROS.tsv",future)):
        publish_once(exp/name, data.getvalue().encode("utf-8"))
    print("verified", file_sha(exp/"gym.json"), count, "entries", len(visited), "distinct", end_checks,
          "final readouts", native, "native predictors")
    print("measured seconds", round(seconds, 3), "peak RAM", peak_ram, "peak GPU", peak_gpu)
    print("tables", 784, 784*5+78*4)


if __name__ == "__main__":
    audit(Path(os.environ["DWM_EXP"])/"F1")
