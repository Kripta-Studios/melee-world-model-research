"""Publish the resource profile of the seven common B48 cells (R3 T-F0-12)."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import re
import statistics

from dwm.farm.sites import LOCAL_TECHNICAL, WSL_GPU, WSL_PROFILE, WSL_SMOKE, origin
from dwm.registry.records import canonical, file_sha, publication, sha

EXP = "F0-profile"
PROFILES = {EXP: "F0-smoke", WSL_PROFILE: WSL_SMOKE}
MARKER = "profile_WSL1.sha256"
RESERVE = 2 * 1024**3
PANEL = ({(a, 12, "arena") for a in ("A", "E-full", "E-matched", "Es", "Xp")}
         | {("A", 6, "base"), ("A", 12, "plat")})
_SITE_FIELDS = ("code_rev", "sim_rev", "adapter_rev", "sim_binary_sha", "data_sha", "env",
                "local_site", "local_site_sha256")
_CLOUD_FIELDS = {"execution_site", "sim_binary_source_sha", "worker_rev", "inventory_sha256", "image_sha256"}


def _local_site(cell):
    """Keep the original signed site and bind it to the software actually measured."""
    if _CLOUD_FIELDS.intersection(cell) or not all(k in cell for k in _SITE_FIELDS):
        raise ValueError("foreign or incomplete WSL site")
    site = {k: cell[k] for k in _SITE_FIELDS}
    loc = site["local_site"]
    if (not isinstance(loc, dict) or set(loc) != {"location", "gpu", "version", "recovery_sha256"}
            or loc["location"] != "WSL" or loc["gpu"] != WSL_GPU
            or type(loc["version"]) is not int or loc["version"] != 1
            or not isinstance(loc["recovery_sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", loc["recovery_sha256"])
            or sha(loc) != site["local_site_sha256"]
            or not isinstance(site["env"], str) or not site["env"].strip()
            or not all(isinstance(site[k], str) and re.fullmatch("[0-9a-f]{64}", site[k])
                       for k in ("code_rev", "adapter_rev", "sim_binary_sha", "data_sha"))
            or not isinstance(site["sim_rev"], str) or not re.fullmatch("[0-9a-f]{40}(?:[0-9a-f]{24})?", site["sim_rev"])):
        raise ValueError("invalid WSL site signature")
    return site


def validate_local(data):
    """Pure checks shared by publication, cost projections and the pre-launch guard."""
    smoke = data["smoke"]
    site = _local_site(data["site"])
    signature = sha(site)
    if (data["schema"] != "dwm-profile/1" or data["jobs"] != 1
            or data["exp_id"] != WSL_PROFILE or smoke["exp_id"] != WSL_SMOKE
            or any(block["code_rev"] != site["code_rev"] or block["site_sha256"] != signature
                   or canonical(block["site"]) != canonical(site) or _CLOUD_FIELDS.intersection(block)
                   for block in (data, smoke))):
        raise ValueError("different WSL cohorts or site signatures")
    devices = set()
    for block, n, seed, panel in ((smoke, 8, 20008, {("A", 6, "base")}), (data, 48, 20144, PANEL)):
        cells = block["cells"]
        if (block["games"] != len(panel) * n or len(cells) != len(panel)
                or {(c["arm"], c["design_D"], c["rival_id"]) for c in cells} != panel):
            raise ValueError("different WSL technical panel")
        for cell in cells:
            gpu = cell["resources"]["gpu"]
            if (cell["n"] != n or cell["lanes"] != n or cell["seed0"] != seed
                    or cell["workers"] != 1 or cell["exec_mode"] != "sim-tape"
                    or _CLOUD_FIELDS.intersection(cell) or gpu["name"] != WSL_GPU
                    or type(gpu["index"]) is not int or gpu["index"] < 0
                    or type(gpu["total_bytes"]) is not int or gpu["total_bytes"] < 1):
                raise ValueError("invalid WSL measurement or GPU")
            devices.add((gpu["index"], gpu["name"], gpu["total_bytes"]))
    if len(devices) != 1:
        raise ValueError("device changed between WSL smoke and profile")


def marker_bytes(checksum):
    return f"{checksum}  {WSL_PROFILE}/profile.json\n".encode()


def _publish_local(out, profile):
    from dwm.farm import integrity

    validate_local(profile)
    marker = integrity.experiment("F0") / MARKER
    expected = marker_bytes(sha(profile))
    seal = out.with_suffix(".sha256")
    # Treat a prior marker as immutable even if both files subsequently disappear.
    if any(p.exists() or p.is_symlink() for p in (out, seal, marker)):
        if (any(p.is_symlink() or not p.is_file() for p in (out, seal, marker))
                or marker.read_bytes() != expected):
            raise ValueError("incomplete or conflicting WSL profile publication")
        integrity.verified_bundle(out.parent, seal.name, (out.name,))
    else:
        publication(marker, expected)
        integrity.sealed(out.parent, seal.name, {out.name: canonical(profile)})
    if marker.read_bytes() != expected:
        raise ValueError("WSL publication marker changed")


def _attempt(root, cell, key, summary, rows):
    from dwm.farm import integrity, measurement, supervisor, thermal

    path = supervisor.finished(root, key, cell)
    if path is None or file_sha(path / "summary.json") != sha(summary):
        raise ValueError("archived attempt changed")
    pid = integrity.safe_run_path(path / "worker.pid").read_bytes()
    if (not pid.endswith(b"\n") or not pid[:-1].isdigit() or pid != f"{int(pid)}\n".encode()
            or integrity.safe_run_path(path / "worker.exit").read_bytes() != b"0\n"):
        raise ValueError("invalid worker process identity or exit")
    if "resources" not in summary:
        raise ValueError("missing per-worker resource record")
    record = summary["resources"]
    play, load, frames = summary["wall_s"], summary["load_s"], summary["frames"]
    measurement.validate(record, cell, rows, pid=int(pid), wall_s=play)
    if (record["measured_s"] < play + load or any(
            type(r.get("wall_s")) not in (float, int) or not 0 < r["wall_s"] <= play
            or r["jobs_concurrent"] != 1 for r in rows)):
        raise ValueError("durations or concurrent jobs differ from batch")
    games = []
    for row in sorted(rows, key=lambda x: x["seed"]):
        game = {k: row[k] for k in ("seed", "stage", "a_port", "frames", "physical_frames",
                                    "logical_frames", "wall_s", "timeout")}
        if "shadow_rollouts" in row["telemetry"]:
            game["shadow_rollouts"] = row["telemetry"]["shadow_rollouts"]
        games.append(game)
    clocks = None
    if record["shadow_steps"]:
        clocks = {k: sum(g["shadow_rollouts"][k] for g in games)
                  for k in ("total", "terminal", "early_terminal", "native_steps")}
    metadata = {k: cell[k] for k in ("arm", "design_D", "delay_D", "rival_id", "rival_delay",
                                     "seed0", "workers", "lanes", "exec_mode")}
    attempt, = (v for v in supervisor.attempts(root) if v["cell_id"] == key and v["status"] == "COMPLETE")
    observation = attempt.get("thermal")
    thermal.validate(observation)
    return dict(**metadata, cell_id=key, attempt_id=summary["attempt_id"], n=len(games),
                summary_sha256=sha(summary), manifest_sha256=summary["manifest_sha256"],
                results_sha256=summary["results_sha256"], games=games,
                physical_frames=frames, mean_frames_per_game=frames / len(games),
                median_frames_per_game=statistics.median(g["physical_frames"] for g in games),
                wall_s=play, load_s=load, fps=frames / play,
                fps_including_load=frames / (play + load), fps_measured=frames / record["measured_s"],
                shadow_ms=record["shadow_ms"], shadow_rollouts=clocks,
                es_verification_ms=record["es_verification_ms"], resources=record, thermal=observation)


def _verified(exp):
    from dwm.eval import analyze
    from dwm.farm import campaign, integrity, supervisor
    from dwm.farm.normalize import complete_rows
    from dwm.registry import report

    root, archive = supervisor.run_root(exp), integrity.experiment(exp)
    names = ("contract.json", "contract.sha256", "PREREG.md", "prereg.json", "PREREG.sha256",
             "manifest.json", "attempts.jsonl", "rows.jsonl", "analysis.json", "REPORT.md")
    if any((archive / name).is_symlink() or not (archive / name).is_file() for name in names):
        raise ValueError("missing or linked campaign evidence")
    hashes = {k: file_sha(archive / k) for k in names}
    report.check(exp)
    contract = campaign.load_contract(exp)
    summaries = analyze.technical_summaries(exp)
    rows = [integrity.strict_json(line) for line in (archive / "rows.jsonl").read_bytes().splitlines()]
    grouped = defaultdict(list)
    for row in complete_rows(rows, contract):
        grouped[row["cell_id"]].append(row)
    if set(grouped) != set(summaries) or len(rows) != analyze.TECHNICAL[exp]:
        raise ValueError("missing technical cells")
    cells = [_attempt(root, c, k, summaries[k], grouped[k]) for k, c in contract["cells"].items()]
    expected = (8, 20008, 1) if origin(exp) == "F0-smoke" else (48, 20144, 7)
    if any((c["n"], c["seed0"], len(cells)) != expected for c in cells):
        raise ValueError("wrong size or seed block")
    if any(file_sha(archive / k) != v for k, v in hashes.items()):
        raise ValueError("evidence changed during profile")
    result = dict(exp_id=exp, games=len(rows), code_rev=contract["code_rev"], sha256=hashes, cells=cells)
    if exp in LOCAL_TECHNICAL:
        sites = [_local_site(c) for c in contract["cells"].values()]
        if len({sha(site) for site in sites}) != 1:
            raise ValueError("WSL site changed across the campaign")
        result.update(site=sites[0], site_sha256=sha(sites[0]))
    return result


def _summary(cells):
    frames = sum(c["physical_frames"] for c in cells)
    wall = math.fsum(c["wall_s"] for c in cells)
    load = math.fsum(c["load_s"] for c in cells)
    n = sum(c["n"] for c in cells)
    waits = [c["thermal"]["before"]["wait_s"] for c in cells if c["thermal"] is not None]
    wait = math.fsum(waits) if len(waits) == len(cells) else None
    return dict(games=n, physical_frames=frames, mean_frames_per_game=frames / n,
                preflight_wait_s=wait, measured_plus_wait_s=(
                    math.fsum(c["resources"]["measured_s"] for c in cells) + wait if wait is not None else None),
                wall_s=wall, load_s=load, fps=frames / wall, fps_including_load=frames / (wall + load),
                max_rss_bytes=max(c["resources"]["rss_budget_bytes"] for c in cells),
                max_cuda_reserved_bytes=max(c["resources"]["gpu"]["reserved_peak_bytes"] for c in cells),
                min_global_free_bytes=min(c["resources"]["gpu"]["min_sampled_free_bytes"] for c in cells))


def build(exp, out):
    from dwm.farm import integrity

    if exp not in PROFILES or Path(out) != integrity.experiment(exp) / "profile.json" or Path(out).is_symlink():
        raise ValueError("profile output must be the canonical F0-profile artifact")
    smoke, profile = _verified(PROFILES[exp]), _verified(exp)
    if (smoke["exp_id"] != PROFILES[exp] or profile["exp_id"] != exp
            or smoke["code_rev"] != profile["code_rev"]):
        raise ValueError("technical campaigns used different revisions")
    cells = profile["cells"]
    config = {(c["arm"], c["design_D"], c["rival_id"]) for c in cells}
    if config != PANEL:
        raise ValueError("different technical panel")
    gpus = [c["resources"]["gpu"] for c in cells]
    if len({(g["index"], g["name"], g["total_bytes"]) for g in gpus}) != 1:
        raise ValueError("device changed across measured blocks")
    maximum = max(c["resources"]["rss_budget_bytes"] for c in cells)
    jobs = 1  # the only tested level, no extrapolation of throughput or capacity
    arms = defaultdict(list)
    for c in cells:
        arms[c["arm"]].append(c)
    profile.update(schema="dwm-profile/1", jobs=jobs, max_rss_bytes=maximum,
                   reserve_bytes=RESERVE, memory_budget_bytes=jobs * maximum + RESERVE,
                   smoke=smoke, aggregate=_summary(cells),
                   by_arm={name: _summary(group) for name, group in arms.items()},
                   pid_vram_complete=all(g["pid_vram_sampled_peak_bytes"] is not None for g in gpus),
                   clocks=dict(fps="physical frames / elapsed batch seconds",
                               shadow_ms="one native rollout duration per batch decision",
                               es_verification_ms="independent endpoint verification per batch",
                               terminal="native state freezes at done, presentation remains at F+D"),
                   capacity="one worker at the tested concurrency plus a 2 GiB reserve")
    if exp == WSL_PROFILE:
        _publish_local(Path(out), profile)
    else:
        integrity.sealed(Path(out).parent, "profile.sha256", {"profile.json": canonical(profile)})
    if file_sha(out) != sha(profile):
        raise ValueError("published profile differs from reconstruction")
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", choices=tuple(PROFILES), default=EXP)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = build(args.exp, args.out)
    print(canonical(dict(sha256=sha(data), jobs=data["jobs"], memory_budget_bytes=data["memory_budget_bytes"],
                         **data["aggregate"])).decode())


if __name__ == "__main__":
    main()
