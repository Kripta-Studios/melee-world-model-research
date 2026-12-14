"""Join frozen F1 receipts on file, variant, panel, representation and training step."""
from itertools import product
import os
from pathlib import Path
import re
from types import SimpleNamespace

from dwm.data import leak
from dwm.eval import field_scores, gym, gym_faynt, gym_schema, gym_snapshot
from dwm.eval import matrix_probes, panels, perm_obs, probes
from dwm.registry.frozen import check_file
from dwm.registry.records import sha, file_sha
from dwm.train import gym_provider, matrix_source, recipes


# Content addresses of the registered outputs, never thresholds on scientific results.
GYM = "539a03cb1e2a608dd75f2e1c3d016322a83022b8556820ca7f29c2139ae6b7fc"
PERM = "481d35044810be45501bf65c1c335b6ee86fbe3996ca46929b9dfe5803ab2fea"
L0 = {
    "probes_l0": "db264effa639e9dc18bc4deeaf53ec92c8d0c34ffd5c061159574f48f20c05bb",
    "probes_l0_rpar_va": "5e6049967577075e73bfb58b0473a815e4f29ac0889a8122dd618e942d6ba909",
}
REPS = ("h_pre", "z_post")
HEADS = ("linear", "mlp")
VIEWS = tuple("/".join(v) for v in product(REPS, HEADS, ("own", "opponent")))
BASE = {"l0_s1", "rnd_l0_s0"}


def require(ok, label):
    if not ok:
        raise ValueError(f"F1 evidence mismatch: {label}")


def checked(path, digest):
    check_file(path, digest)
    return matrix_source.sealed(path)


def cohort(meta, split, size):
    ids = meta["game_sha1"]
    expected = "train" if split == "rpar_train" else "val_a"
    require(meta["split"] == split and meta["games"] == len(ids) == len(set(ids)) == size
            and meta["observations"] == size*32 and meta["anchors"] == size*16
            and all(leak.partition(x) == expected for x in ids), split)


def runs(root, ckpt):
    """Constrain paths before load_manifest replays budget and verifies every weight."""
    path = root/"runs.json"
    manifest = checked(path, panels.RUNS)
    require(ckpt.resolve(strict=True) == Path(os.environ["G"]).resolve()/"dwm-ckpt", "checkpoint root")
    for name, run in manifest["runs"].items():
        folder = ckpt/"enc"/name
        require(str(folder) == run["directory"] and folder.resolve(strict=True) == folder.absolute(),
                "run directory")
        for file in ("run.json", "config.json", "config.json.sha256", "log.jsonl", "gradient_norms.json"):
            require(not (folder/file).is_symlink(), file)
        check_file(folder/"run.json", run["run_sha256"])
        data = recipes.parse(folder/"run.json")
        require(data["files"] == run["snapshots"] and data["inputs"] == manifest["inputs"], name)
        for key, snap in run["snapshots"].items():
            weight = folder/(key+".pt")
            require(snap["file"] == weight.name and not weight.is_symlink()
                    and weight.stat().st_size == snap["bytes"], name+"/"+key)
    require(matrix_probes.load_manifest(path) == manifest, "runs")
    return manifest


def baseline(root, ckpt, p):
    official = ckpt/"l0/w1l_actions_s1.pt"
    check_file(official, probes.L0_SHA)
    check_file(official.with_suffix(".config.json"), probes.L0_CONFIG)
    require(recipes.parse(official.with_suffix(".config.json"))["train_games"] == p["train"]["game_sha1"],
            "L0 training games")
    for stem, digest in L0.items():
        path = root/(stem+".json")
        check_file(path, digest)
        doc = recipes.parse(path)
        subset = stem.endswith("rpar_va")
        val = doc["validation"]
        cohort(val, "rpar_val_a" if subset else "val_a", 60 if subset else 128)
        require(doc["schema"] == "dwm-probes/1" and doc["historical_replication"] is False
                and doc["descriptive_subset"] is subset and doc["fields"] == ["action"]
                and doc["design_sha256"] == sha(probes.design()) and doc["train"] == p["train"]
                and val["game_sha1"] == p["validation"]["game_sha1"][:val["games"]]
                and (subset or val == p["validation"])
                and doc["models"] == {name: p["models"][name] for name in BASE}
                and set(doc["table"]) == {f"{name}/{v}/action" for name in BASE for v in VIEWS},
                stem)
        aux = root/(stem+".by_game.npz")
        require(doc["by_game"] == dict(file=aux.name, sha256=file_sha(aux), unit="game"), aux.name)


def endpoints(m, p):
    require(set(p["models"]) == set(p["controls"]) == set(m["runs"]) | BASE, "variant coverage")
    initials = {}
    out = {}
    for name, d in p["models"].items():
        if name in BASE:
            trained = name == "l0_s1"
            require(d["checkpoint_sha256"] == (probes.L0_SHA if trained else None)
                    and d["config_sha256"] == probes.L0_CONFIG and d["trained"] is trained
                    and p["controls"][name] == "rnd_l0_s0", name)
            snapshots = {"final": dict(encoder_sha256=d["encoder_sha256"],
                                       sha256=d["checkpoint_sha256"], step=d["step"])}
        else:
            run = m["runs"][name]
            snapshots = {k.removeprefix("step_"): v for k, v in run["snapshots"].items()}
            width = d["latent_dim"]
            control = f"rnd{width}_s0"
            require(set(snapshots) == set(gym.STEPS) and d["seed"] == run["seed"]
                    and d["trained"] == (not run["control"]) and d["config_sha256"] == run["config_sha256"]
                    and d["control"] == p["controls"][name] == control
                    and d["step"] == run["updates"] == (0 if run["control"] else m["optimization_steps"]),
                    name)
            initial = snapshots["0"]["encoder_sha256"]
            require(initials.setdefault((width, d["seed"]), initial) == initial, "unpaired initial encoder")
        final = snapshots["final"]
        require(final["encoder_sha256"] == d["encoder_sha256"] and final["sha256"] == d["checkpoint_sha256"]
                and final["step"] == d["step"], name+" probe endpoint")
        out[name] = dict(seed=d["seed"], trained=d["trained"], control=p["controls"][name],
                         kind=d["kind"], config_sha256=d["config_sha256"], snapshots=snapshots)
    return out


def readouts(ckpt, p, h):
    ctx = h["context"]
    require(ctx["schema"] == "dwm-readout-binding/1" and ctx["manifest_sha256"] == panels.RUNS
            and ctx["config_sha256"] == p["design_sha256"]
            and ctx["train"] == p["train"]["anchor_manifest_sha256"]
            and ctx["val"] == p["validation"]["anchor_manifest_sha256"]
            and ctx["model_sha256"] == {k: v["encoder_sha256"] for k, v in p["models"].items()},
            "readout context")
    base = ckpt/"probes"/sha(ctx)
    require(base.resolve(strict=True) == base.absolute(), "readout directory")
    expected = {"/".join(t) for t in product(p["models"], REPS, HEADS)}
    require(set(h["heads"]) == expected, "readout coverage")
    for key, rec in h["heads"].items():
        path = base/(key.replace("/", "_")+".pt")
        require(rec["context"] == ctx and rec["path"] == str(path) and rec["key"] == key.split("/")
                and matrix_source.sealed(path.with_suffix(".json")) == rec, key)
        check_file(path, rec["sha256"])
    return {k: v["sha256"] for k, v in h["heads"].items()}


def probe_matrix(root, m, p):
    cfg = matrix_probes.protocol()
    g = root/"probes.by_game.npz"
    require(p["schema"] == "dwm-matrix-probes/1" and p["phase"] == "F1" and p["selection"] is None
            and p["runs_sha256"] == panels.RUNS and p["design"] == cfg and p["design_sha256"] == sha(cfg)
            and p["readouts"] == dict(file="probes.readouts.json", sha256=panels.HEADS)
            and p["by_game"] == dict(file=g.name, sha256=panels.GAMES, unit="game", axes=["game", "perspective"])
            and file_sha(g) == panels.GAMES and p["replicates"] == 10000
            and tuple(p["fields"]) == field_scores.FIELDS and tuple(p["auxiliary"]) == field_scores.EXTRA_FIELDS
            and m["inputs"]["stats_sha256"] == probes.RPAR_SHA, "probe design")
    for label, key, split, n in (("train", "train", "rpar_train", 512), ("validation", "val", "val_a", 128)):
        cohort(p[label], split, n)
        require(p[label]["inputs"] == m["inputs"][key], label+" inputs")
    fields = p["fields"] + p["auxiliary"]
    suffixes = {v+"/"+f for v in VIEWS for f in fields}
    means = {k+"_avg" for k in cfg["execution"]["seed_groups"]}
    contrasts = {f"inv_minus_{k}/{s}" for k in ("noinv", "invperm") for s in ("s0", "s1", "s2", "avg")}
    contrasts.add("inv_minus_inv_k4/s0")
    for name, prefixes in (("table", p["models"]), ("seed_means", means), ("contrasts", contrasts)):
        require(set(p[name]) == {k+"/"+s for k in prefixes for s in suffixes}, name)
    for key, rec in p["table"].items():
        name = rec["model"]
        require(key == "/".join(rec[k] for k in ("model", "representation", "head", "role", "field"))
                and ("random_minus_model" in rec) == (p["controls"][name] != name), key)
    return means


def temporal(root, m, p, means):
    d = checked(root/"perm_obs.json", PERM)
    require(d["schema"] == "dwm-perm-obs/1" and d["phase"] == "F1" and d["protocol"] == "M-PERM-obs"
            and d["selection"] is None and d["causal_claim"] is False and d["gap"] == "random minus model"
            and d["runs_sha256"] == panels.RUNS and d["probes_sha256"] == panels.PROBES
            and d["by_game_sha256"] == panels.GAMES and d["train"] == p["train"]
            and d["validation"] == p["validation"] and tuple(d["lags"]) == tuple(perm_obs.LAGS)
            and set(d["persistence"]) == set(map(str, d["lags"])) and set(d["views"]) == set(VIEWS)
            and sha(d["matched"]) == sha(perm_obs.intervention(m, root)), "M-PERM-obs")
    for view, block in d["views"].items():
        require(set(block["models"]) == set(p["models"]) | means, view)
        for name, model in block["models"].items():
            for field in field_scores.FIELDS:
                key = f"{name}/{view}/{field}"
                prior = p["seed_means"][key] if name in means else p["table"][key]["scores"]
                perm_obs.aligned(model["skill"][field], prior["skill"])
                if name not in means and name != p["controls"][name]:
                    perm_obs.aligned(model["random_minus_model"]["fields"][field],
                                     p["table"][key]["random_minus_model"]["skill"])
        for field in field_scores.FIELDS:
            perm_obs.aligned(block["gap_k4_minus_k1"]["fields"][field],
                             p["contrasts"][f"inv_minus_inv_k4/s0/{view}/{field}"]["skill"])


def bundles(provider, m):
    folder, transfer, received, closed = gym_provider.deployment(provider["allocation"])
    info = gym_provider.inventory(folder, transfer, received)
    require(provider["info"] == info and provider["worker"] == transfer and provider["closure"] == closed
            and provider["received_sha256"] == received["sha256"] and provider["runs_sha256"] == panels.RUNS
            and provider["probes_sha256"] == panels.PROBES, "intermediate probe receipts")
    expected = {s["encoder_sha256"] for r in m["runs"].values() if not r["control"]
                for key, s in r["snapshots"].items() if key != "final"}
    index = {}
    for filename, bundle in info["files"].items():
        for key in bundle["keys"]:
            require(key not in index, "duplicate probe bundle")
            index[key] = filename
    require(index == provider["index"] and set(index) == expected, "intermediate probes")
    return {key: info["files"][filename]["sha256"] for key, filename in index.items()}


def gym_entry(name, step, entry, variant, context, p, heads, intermediate):
    snap = variant["snapshots"][step]
    digest = snap["encoder_sha256"]
    native = entry["representations"]["z_post"]["smoothness"]["native"]
    pred = entry["predictor_sha256"]
    require(entry["encoder_sha256"] == digest and entry["checkpoint_sha256"] == snap["sha256"]
            and entry["data_step"] == snap["step"] and entry["seed"] == variant["seed"]
            and entry["config_sha256"] == variant["config_sha256"]
            and ((pred is None and native is None) or
                 (native is not None and re.fullmatch("[a-f0-9]{64}", pred or ""))), name+"/"+step)
    endpoint = SimpleNamespace(name=name, details=dict(encoder_sha256=digest, kind=variant["kind"]))
    predictor = None if native is None else dict(horizon=native["horizon"], sha256=pred)
    identity = gym_snapshot.identity(endpoint, predictor, p)
    require(entry["evaluation_key"] == sha(dict(context=context, identity=identity)), "gym evaluation key")
    sources = {}
    for rep in REPS:
        sources[rep] = {}
        if identity["original"]:
            gym_snapshot.verify_points(entry["representations"][rep], name, rep, p)
        for head in HEADS:
            if identity["original"]:
                receipt = dict(source="F1-3", sha256=heads[f"{name}/{rep}/{head}"])
            else:
                receipt = dict(source="F1-4", sha256=intermediate[digest], key=[digest, rep, head])
            sources[rep][head] = receipt
    require(entry["readouts"] == sources, "gym readout mismatch")


def replay_gym(root, m, p, variants, heads):
    doc = checked(root/"gym.json", GYM)
    gym_schema.validate(doc)
    dist = doc["distributions"]
    replay = dist["replays"]
    cfg = gym.protocol()
    require(doc["phase"] == "F1" and replay["status"] == "done" and replay["protocol"] == cfg
            and replay["train"] == p["train"] and replay["validation"] == p["validation"]
            and all(dist[k] == dict(status="pending", task="T-F2-06") for k in ("simtraj", "bank")),
            "replay distribution")
    provider = matrix_source.sealed(root/"gym_provider.json")
    ctx = doc["context"]
    require(ctx["schema"] == "dwm-gym-binding/1" and ctx["runs_sha256"] == panels.RUNS
            and ctx["probes_sha256"] == panels.PROBES and ctx["readouts_sha256"] == panels.HEADS
            and ctx["provider_sha256"] == sha(provider) and ctx["protocol_sha256"] == sha(cfg)
            and ctx["train"] == p["train"]["anchor_manifest_sha256"] and ctx["code_rev"] == doc["code_rev"]
            and ctx["validation"] == p["validation"]["anchor_manifest_sha256"], "gym context")
    intermediate = bundles(provider, m)
    policy = replay["policy"]
    directory = Path(os.environ["G"])/"melee-llm/vendor/Faynt-Tournament/weights/Faynt-10M-Arena"
    for filename, key in (("model.safetensors", "weights_sha256"), ("config.json", "config_sha256")):
        require(policy[key] == gym_faynt._ARENA[filename], "policy reference")
        check_file(directory/filename, policy[key])
    binding = dict(ctx, policy_sha256=sha(policy))
    count = 0
    for name, variant in variants.items():
        rows = replay["measurements"][name]
        require(set(rows) == set(variant["snapshots"]), "gym steps")
        for step, entry in rows.items():
            gym_entry(name, step, entry, variant, binding, p, heads, intermediate)
            count += 1
    require(count == 98, "replay inventory")
    return dict(final_readouts=heads, intermediate_readouts=intermediate,
                policy=policy["weights_sha256"], policy_config=policy["config_sha256"])


def verify(root):
    ckpt = Path(os.environ["DWM_CKPT"])
    m = runs(root, ckpt)
    p = checked(root/"probes.json", panels.PROBES)
    h = checked(root/"probes.readouts.json", panels.HEADS)
    variants = endpoints(m, p)
    baseline(root, ckpt, p)
    means = probe_matrix(root, m, p)
    heads = readouts(ckpt, p, h)
    temporal(root, m, p, means)
    weights = replay_gym(root, m, p, variants, heads)
    return variants, weights
