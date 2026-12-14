"""Materialize, seal and recheck R3 experiments. Building never starts a game."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import subprocess

from farm.run import STAGES
from dwm import contract as rules
from dwm.farm.design import IDS as DESIGN_IDS, COLLECTION, design, pair_group, seed_group
from dwm.farm import sites
from dwm.farm.integrity import cell_id, experiment, validate_campaign, sealed, verified_bundle, strict_json
from dwm.registry import access
from dwm.registry.frozen import model_files
from dwm.registry.records import canonical, code_revision, file_sha, sha

# One execution registry for build, supervisor and worker. The original
# scientific designs keep their exact R3 enumeration in design.IDS.
IDS = (*DESIGN_IDS, *sites.LOCAL_TECHNICAL)

EXTERNAL = {"ditto_v4": "fox_d18_ditto_v4", "imitation_v3": "fox_d18_imitation_v3",
            "anti_yoshi": "fox_d18_vs_yoshi_v3"}
PREDICTORS = {"S", "S-geo", "H", "H-SUP", "H-RND", "L0", "L2-Z"}
TECHNICAL = {"A", "A0", "E-full", "E-matched", "Ea", "Es", "Xp", "Xz", "Xq", "N2"}


def model_digest(path):
    files = model_files(path)
    if len(files) == 1:
        return file_sha(files[0])
    root = Path(path).resolve()
    return sha({p.relative_to(root).as_posix(): file_sha(p) for p in files})


def revisions():
    sim = Path(os.environ["MELEE_SIM"])
    data = Path(os.environ["MSL_DATA_DIR"])
    files = [p for p in data.rglob("*") if p.is_file() and p.suffix.lower() in {".dol", ".usd", ".dat", ".json"}]
    if not files or any(p.is_symlink() or p.name.lower() in {"user.json", "credentials.json", "secrets.json"}
                        or p.name.lower().startswith((".env", "token", "auth.")) for p in files):
        raise ValueError("invalid simulator data inventory")
    remote = bool(os.environ.get("DWM_CLOUD_WORKER"))
    if remote:
        from dwm.cloud.runtime import SIM, worker_revisions
        sim_rev = SIM
    else:
        sim_rev = subprocess.check_output(["git", "-C", sim, "rev-parse", "HEAD"], text=True).strip()
    adapter = Path(os.environ["G"]) / "w/pilot/e1/adapter_faynt.py"
    result = dict(code_rev=code_revision(), sim_rev=sim_rev, adapter_rev=file_sha(adapter),
                  sim_binary_sha=file_sha(sim / "build/melee_core/python-release/libmelee_core.so"),
                  data_sha=sha({p.relative_to(data).as_posix(): file_sha(p) for p in files}),
                  env=f"{platform.system()} {platform.machine()} Python {platform.python_version()}")
    if remote:
        return worker_revisions(result)
    if os.environ.get("DWM_CLOUD_CONTEXT"):
        from dwm.cloud.runtime import local_revisions
        return local_revisions(result)
    if os.environ.get("DWM_CLOUD_QUEUE"):
        raise ValueError("cloud queue without a verified execution site")
    return result


def decisions_for(exp):
    """Select only decisions that predate this experiment."""
    root = Path(os.environ["DWM_EXP"])
    decisions = {}
    if exp.startswith("F3b") or exp in {"F4d", "F4d-collect", "F4e"} or exp.startswith(("F5-", "F6-")):
        wc = root / "F2/WCAND.json"
        if wc.is_file():
            decisions["W-cand"] = json.loads(wc.read_text())["W-cand"]
    if exp in {"F4d", "F4d-collect", "F4e"} or exp.startswith(("F5-", "F6-")):
        choice = root / "F3/WSTAR.json"
        if choice.is_file():
            decisions["W*"] = json.loads(choice.read_text())["W*"]
        cc = root / "F4/CSTAR.json"
        if cc.is_file():
            c = json.loads(cc.read_text())
            decisions.update({key: c[key] for key in ("C*", "C_info")})
    spec = experiment(exp) / "design.json"
    if spec.is_file():
        explicit = strict_json(spec.read_text())
        if set(explicit) - {"collection", "yoshi_panel", "n_seeds", "H2b", "H2z_sup", "power"}:
            raise ValueError("unknown design override")
        if set(explicit).intersection({"power", "H2z_sup"}) and exp != "F6-1":
            raise ValueError("power parameters must precede F6-1")
        if "H2z_sup" in explicit and type(explicit["H2z_sup"]) is not bool:
            raise ValueError("declare H2z superiority explicitly")
        decisions.update(explicit)
    if exp == "F6-2":
        from dwm.eval.prereg import verify
        earlier = verify("F6-1")["decisions"]
        decisions["H2b"] = earlier["H2b"]
        decisions["H2z_sup"] = earlier.get("H2z_sup", False)
    return decisions


class Inventory:
    def __init__(self):
        folder = access.registry()
        self.arms = strict_json((folder / "arms.json").read_text())
        self.remote = strict_json((folder / "rivals.json").read_text()) if (folder / "rivals.json").is_file() else {}
        self.hashes = {}

    def digest(self, path):
        if path not in self.hashes:
            self.hashes[path] = model_digest(path)
        return self.hashes[path]

    def native(self, name):
        path = Path(os.environ["MD"]) / "vendor/Faynt-Tournament/weights" / ("Faynt-" + name)
        return name, self.digest(path)

    def model(self, arm, seed=0, character="FOX"):
        matches = [r for r in self.arms if r["arm"] == arm and r["ready"] and
                   r.get("training_seed", 0) == seed and r.get("character", "FOX") == character]
        if len(matches) != 1:
            raise ValueError(f"need one registered {arm} s{seed} {character} checkpoint")
        path = Path(matches[0]["checkpoint"])
        if not path.is_absolute() or not path.resolve().is_relative_to(Path(os.environ["DWM_CKPT"]).resolve()):
            raise ValueError("invalid checkpoint root")
        digest = self.digest(path)
        if digest != matches[0]["sha"]:
            raise ValueError(f"{arm} weights differ from registry")
        return str(path), digest

    def rival(self, request):
        rid = request.rival
        if rid in ("arena", "base"):
            delay = 0 if rid == "arena" else request.d
            name, digest = self.native("10M-" + rid.title())
            return f"faynt:{name},delay={delay},own=1,pseed=2,tape=1/FOX", delay, digest
        model = EXTERNAL.get(rid, rid)
        entry = self.remote.get(model)
        if entry is None or type(entry.get("delay")) != int:
            raise ValueError(f"uninspected rival {rid}")
        if Path(model).name != model:
            raise ValueError("invalid model name")
        source = Path(os.environ["MD"]) / "vendor/slippi-ai/models" / (model + ".onnx")
        if source not in self.hashes:
            self.hashes[source] = file_sha(source)
        if self.hashes[source] != entry["sha256"]:
            raise ValueError(f"rival {rid} changed")
        return f'phillip:{model}/{entry.get("character", "FOX")}', entry["delay"], entry["sha256"]


def _observer_flags(exp):
    """Single source for the sealed cell and the evaluated player's spec."""
    return dict(telemetry=exp not in COLLECTION,
                simlog=exp in COLLECTION or exp in {"F3b", "F3b-alt", "F4d"})


def policy(request, inventory, decisions, exp):
    arm = request.name
    char, seed = request.character, request.seed
    kind, extra = "faynt", []
    modules = {}
    world = decisions.get("W*") if arm == "P" else arm
    predictor = world in PREDICTORS
    consumer = "faynt-frozen" if arm in TECHNICAL or predictor and arm != "P" else arm
    if consumer == "faynt-frozen":
        name, modules["consumer"] = inventory.native("10M-Arena")
    else:
        name, modules["consumer"] = inventory.model(arm, seed, char)
    if arm == "N2":
        kind = "neutral2"
    elif arm in {"A", "A0"} and exp == "F0a":
        pass  # F0a compares the original actuation queue on both sides.
    elif predictor or arm in TECHNICAL:
        kind = "present"
        extra.append("arm=" + rules.ARM_SPECS[world])
        if predictor:
            wm, modules["wm"] = inventory.model(world, request.world_seed, char)
            extra.extend(("wm=" + wm, "item_mode=I1"))
        if arm == "P":
            extra.append("unc=1")
        if arm == "Xq":
            q, modules["q"] = inventory.model("q-lim")
            extra.extend(("opp=q", "q=" + q))
        if request.selector == "neutral2":
            extra.append("neutral2=1")
    elif arm.startswith("CQ-"):
        extra.extend(("queue=" + ("pad" if arm == "CQ-pad" else "full"), "dcode=1"))
    elif arm == "CM":
        extra.append("dcode=1")
    extra.extend((f"delay={request.delay}", f"own={request.own}", "pseed=1", "tape=1"))
    flags = _observer_flags(exp)
    if flags["telemetry"]:
        extra.append("tele=1")
    if flags["simlog"]:
        extra.append("simlog=1")
    spec = f"{kind}:{name}," + ",".join(extra) + "/" + char
    return spec, modules, consumer, world


def build_cell(exp, r, decisions, inventory, rev, campaign_seed=1):
    bot, modules, consumer, world = policy(r, inventory, decisions, exp)
    rival, rival_delay, rival_sha = inventory.rival(r)
    a, b = (bot, rival) if r.orientation == "AB" else (rival, bot)
    mode = r.mode
    opponent = {"Xp": "persist", "Xq": "q-lim", "Xz": "neutral", "Es": "truth",
                "E-full": "truth", "Ea": "truth", "E-matched": "truth"}.get(r.name, "persist" if "wm" in modules else "none")
    role = "confirmatorio" if exp in ("F6-1", "F6-2", "F6-R") else "desarrollo"
    is_remote = rival.startswith("phillip:")
    rng = dict(algorithm="Philox", campaign_seed=campaign_seed, batch=r.count,
               roles=["policy", "rival", "q", "telemetry"], remote_batch_seed=r.start if is_remote else None,
               remote_batch_order=list(range(r.count)) if is_remote else [])
    return dict(exp_id=exp, label=role, pair_group=pair_group(exp), campaign_seed=campaign_seed,
                arm=r.name, base_arm=world, consumer=consumer, encoder=world if "wm" in modules else "none",
                opponent_model=opponent, selector=r.selector, training_seed=r.seed, world_seed=r.world_seed,
                ckpt_sha=modules.get("wm") if consumer == "faynt-frozen" and "wm" in modules else modules["consumer"],
                module_sha=modules, ckpt_id=f"{r.name}_s{r.seed}", delay_D=r.delay, design_D=r.d,
                rival_delay=rival_delay, rival_id=r.rival, rival_sha=rival_sha, own=r.own,
                a=a, b=b, a_char=a.rsplit("/", 1)[1], b_char=b.rsplit("/", 1)[1],
                block=r.start, block_mode=mode, seed0=r.start, seed_group=seed_group(exp),
                games=r.count, lanes=r.count, workers=1, orientation=r.orientation, split=r.split,
                stages=STAGES, ucf=True, rng=rng, exec_mode="sim-tape", request=asdict(r),
                **_observer_flags(exp), **rev)


def construct(exp, decisions, inventory, rev):
    rev = sites.prepare_revision(exp, rev)
    if rev.get("execution_site"):
        from dwm.cloud.runtime import SCOPE
        if exp not in SCOPE:
            raise ValueError("campaign outside the technical lease")
    cells = [build_cell(exp, r, decisions, inventory, rev) for r in design(exp, decisions)]
    arms = sorted({c["arm"] for c in cells})
    contract = dict(exp_id=exp, code_rev=rev["code_rev"], schema="dwm-campaign/1",
                    campaign_seed=1, pair_group=pair_group(exp), decisions=decisions, arms=arms,
                    cells={cell_id(c): c for c in cells})
    if len(contract["cells"]) != len(cells):
        raise ValueError("duplicate cell")
    validate_campaign(contract)
    return contract


def build(exp):
    directory = experiment(exp)
    contract = construct(exp, decisions_for(exp), Inventory(), revisions())
    if exp in sites.LOCAL_TECHNICAL:
        sites.compare_design(contract, load_contract(sites.origin(exp)))
        if exp == sites.WSL_PROFILE:
            from dwm.registry import report
            report.check(sites.WSL_SMOKE)
    sealed(directory, "contract.sha256", {"contract.json": canonical(contract)})
    print(exp, len(contract["cells"]), "cells sealed", sha(contract))
    return contract


def load_contract(exp):
    bundle = verified_bundle(experiment(exp), "contract.sha256", ("contract.json",))
    contract = strict_json(bundle["contract.json"])
    validate_campaign(contract)
    if contract["exp_id"] != exp:
        raise ValueError("contract in wrong directory")
    return contract


def check_resources(contract, *, record=True, revalidate=False):
    validate_campaign(contract)
    exp = contract["exp_id"]
    if exp in sites.LOCAL_TECHNICAL:
        sites.require_local(exp)
        sites.compare_design(contract, load_contract(sites.origin(exp)))
    access.require(exp, phase=exp, record=False)
    if revalidate:
        expected = construct(exp, decisions_for(exp), Inventory(), revisions())
        if canonical(expected) != canonical(contract):
            raise ValueError("campaign differs from current code, models or design")
    reserved = rules.reserved_hashes()
    seen = set()
    for cell in contract["cells"].values():
        key = cell["seed_group"], cell["seed0"], cell["games"]
        if key[0] != seed_group(exp):
            raise ValueError("wrong seed group")
        if key not in seen:
            access.require_seeds(*key, phase=exp, record=record)
            seen.add(key)
        for d in {cell["delay_D"], cell["design_D"]}:
            if d in rules.D_HELD:
                access.require("D_HELD", phase=exp, record=record)
            elif type(d) is not int or d not in range(19):
                raise ValueError("invalid real delay")
        if cell["rival_sha"] in reserved or EXTERNAL.get(cell["rival_id"], "") in rules.RESERVED_NAMES:
            access.require("reserved_rival", phase=exp, record=record)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--exp", choices=IDS, required=True)
    build(parser.parse_args().exp)


if __name__ == "__main__":
    main()
