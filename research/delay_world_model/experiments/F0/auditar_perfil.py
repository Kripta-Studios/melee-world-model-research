"""Auditoría independiente T-F0-12 para los dos bloques técnicos terminados.

Ejecutar en WSL con el entorno DWM y Python 3.12. Solo se consumen archivos
locales. No se cargan modelos ni se importa la granja. La evidencia omite
resultados de juego y se puede publicar una vez por SHA con --guardar.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median

import numpy as np


REV = "0bcb89218e133be898e75cb82ced7745d6d824584d11acd0f3c59ccdd37629d8"
INVENTORY = "f66c2351dfafde5e6f80d18eb745f0e6dcf700365bff60c8c09cacd608ebaeb8"
BINARY = "86b945eb443334c85c3ef06a0f5463d7822ef5a50953f1c699b7ef9c295b4a3d"
SMOKE, PROFILE = "F0-smoke", "F0-profile"
CLOCKS = ("total", "terminal", "early_terminal", "native_steps")
ARCHIVE = ("manifest.json", "rows.jsonl", "attempts.jsonl")
PANEL = {("A", "base"): "Base", ("A", "plat"): "plat", ("A", "arena"): "Arena",
         **{(arm, "arena"): arm for arm in ("E-full", "E-matched", "Es", "Xp")}}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(obj):
    return digest(canonical(obj))


def check(ok, where):
    if not ok:
        raise ValueError(where)


def equal(got, expected, where):
    check(canonical(got) == canonical(expected), where)


def fields(obj, **expected):
    for k, v in expected.items():
        equal(obj[k], v, f"campo incoherente {k}")


def pick(obj, keys):
    return {k: obj[k] for k in keys.split()}


def integer(x, minimum=0):
    return type(x) is int and x >= minimum


def real(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def parse(data):
    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), "clave JSON duplicada")
        return obj

    def finite(token):
        value = float(token)
        check(math.isfinite(value), "valor JSON no finito")
        return value

    return json.loads(data, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)


class Evidence:
    def __init__(self):
        g = Path(os.environ["G"]).resolve(strict=True)
        self.exp = Path(os.environ["DWM_EXP"]).resolve(strict=True)
        self.runs = Path(os.environ["DWM_RUNS"]).resolve(strict=True)
        check(self.exp == (g / "w/research/delay_world_model/experiments").resolve(strict=True)
              and self.runs == g / "dwm-runs", "raíces WSL ajenas a DWM")
        self.hashes = {}

    def read(self, path):
        check(path.resolve(strict=True) == path and path.is_file(), f"archivo enlazado {path.name}")
        raw = path.read_bytes()
        value = digest(raw)
        check(self.hashes.setdefault(path, value) == value, f"archivo modificado {path.name}")
        return raw

    def doc(self, path):
        data = self.read(path)
        obj = parse(data)
        check(canonical(obj) == data, f"JSON no canónico {path.name}")
        return obj

    def seal(self, root, name, *names):
        seal = self.read(root / (name + ".sha256"))
        expected = "".join(f"{digest(self.read(root / k))}  {k}\n" for k in names)
        check(seal == expected.encode(), f"sello inválido {name}")

    def verify(self):
        for path in self.hashes:
            self.read(path)


def selected(seed):
    # Primer número de la cinta privada de telemetría, independiente del carril.
    key = int.from_bytes(hashlib.sha256(canonical([1, "telemetry", "tele"])).digest()[:16], "little")
    stream = np.random.Philox(key=key, counter=(seed, 0, 0, 0))
    return bool(np.random.Generator(stream).random() < 1 / 8)


def detail(evidence, path, row, lane, delay):
    t, n = row["telemetry"], row["logical_frames"]
    name = f"telemetry-{lane}.json.gz"
    data = evidence.read(path / name)
    check((path / name).stat().st_nlink == 1, "detalle de telemetría enlazado")
    meta = dict(file=name, frames=n, bytes=len(data), regenerable=True, sha256=digest(data))
    equal(t["detail"], meta, "huella de telemetría")
    payload = parse(gzip.decompress(data))
    frames = payload.pop("frames")
    equal(payload, dict(schema="dwm-telemetry/1", seed=row["seed"], lane=lane,
                        policy_port=1 + lane % 2, delay=delay, regenerable=True), "cabecera del carril")
    check(len(frames) == n, "cobertura del detalle")
    for i, f in enumerate(frames):
        check(integer(f["logical_frame"]) and f["logical_frame"] == i
              and integer(f["physical_frame"]) and f["physical_frame"] == i + delay
              and all(type(f[k]) is bool for k in ("fallback", "anim_match_self", "anim_match_opp", "cmd_agree_d0"))
              and all(real(f[k]) for k in ("wm_ms", "pos_sqerr_self", "pos_sqerr_opp")), "muestra del carril")
    p50, p99 = map(float, np.percentile([f["wm_ms"] for f in frames], (50, 99)))
    fields(t, wm_ms_p50=p50, wm_ms_p99=p99, fallback_frames=sum(f["fallback"] for f in frames),
           cmd_agree_d0=sum(f["cmd_agree_d0"] for f in frames) / n)
    for side in ("self", "opp"):
        equal(t["anim_acc_" + side], sum(f["anim_match_" + side] for f in frames) / n, "animación")
        equal(t["pos_rmse_" + side], math.sqrt(math.fsum(f["pos_sqerr_" + side] for f in frames) / n),
              "error de posición")
    return meta


def thermal(doc):
    before, end = doc["before"], doc["after"]
    rows = before["samples"]
    check(len(rows) >= 2, "ventana térmica incompleta")
    for row in [*rows, end]:
        if "unavailable" in row:
            check(row["unavailable"], "falta motivo térmico")
        else:
            check(all(type(row[k]) is int for k in ("core_c", "margin_c"))
                  and all(type(row[k]) is bool for k in ("sw", "hw"))
                  and all(integer(row[k]) for k in ("sm_mhz", "sw_us", "hw_us"))
                  and real(row["power_w"]), "medición térmica")
    times = [r["elapsed_s"] for r in rows]
    check(all(map(real, times)) and all(b - a >= 30 for a, b in zip(times, times[1:])), "muestreo térmico")
    valid = all("unavailable" not in r for r in rows[-2:])
    recent = rows[-2:] if valid else rows[-3:]
    check(valid or (len(recent) == 3 and all("unavailable" in r for r in recent)), "lecturas térmicas")
    check(all(r.get("margin_c", 1) > 0 and not (r.get("hw") or r.get("sw")) for r in recent), "límite activo")
    fields(before, wait_s=times[-1], confirmed=valid)
    for k in ("sw_us", "hw_us"):
        observed = {r[k] for r in recent if k in r}
        check(len(observed) <= 1 and all(map(integer, observed)), "contadores térmicos inestables")
        delta = None
        if all("unavailable" not in r for r in (rows[-1], end)) and end[k] >= rows[-1][k]:
            delta = end[k] - rows[-1][k]
        equal(doc["delta_" + k], delta, "incremento térmico")


def resources(r, cell, frames, play, load):
    fields(r, schema="dwm-worker-resources/1", arm=cell["arm"], ticks=max(frames),
           physical_frames=sum(frames), sample_target_s=1.0)
    check(integer(r["pid"], 1) and integer(r["samples"], 4) and real(r["measured_s"])
          and r["measured_s"] >= play + load and real(r["max_sample_gap_s"])
          and r["max_sample_gap_s"] <= r["measured_s"], "cobertura del proceso")
    child = r["phillip"]
    if cell["rival_id"] == "plat":
        check(child and child["provider"] == "CPUExecutionProvider" and integer(child["pid"], 1)
              and child["pid"] != r["pid"] and integer(child["max_rss_bytes"], 1), "proceso Phillip")
    else:
        check(child is None, "proceso Phillip inesperado")
    worker, reaped = r["worker_max_rss_bytes"], r["max_reaped_child_rss_bytes"]
    overlap = r["concurrent_probe_rss_budget_bytes"]
    check(integer(worker, 1) and integer(reaped) and integer(overlap) and overlap <= reaped
          and (child or not overlap) and integer(r["rss_sum_sampled_peak_bytes"], 1)
          and r["rss_sum_sampled_peak_bytes"] <= r["rss_budget_bytes"], "RSS del proceso")
    fields(r, rss_budget_bytes=worker + max(reaped, child["max_rss_bytes"] if child else 0) + overlap)
    gpu = r["gpu"]
    fields(gpu, allocator="torch.cuda", name="NVIDIA GeForce RTX 4090", pid_sample_target_s=30.0)
    total, peak = gpu["total_bytes"], gpu["pid_vram_sampled_peak_bytes"]
    free, reason = gpu["min_sampled_free_bytes"], gpu["pid_vram_unavailable"]
    check(integer(gpu["index"]) and integer(gpu["pid_samples"], 2) and integer(total, 1)
          and integer(gpu["allocated_peak_bytes"], 1) and integer(gpu["reserved_peak_bytes"], 1)
          and gpu["allocated_peak_bytes"] <= gpu["reserved_peak_bytes"] <= total
          and integer(free) and integer(gpu["initial_free_bytes"]) and free <= gpu["initial_free_bytes"] <= total
          and ((peak is None and isinstance(reason, str) and reason.strip())
               or (integer(peak, 1) and peak <= total and reason is None)), "contabilidad CUDA")
    fields(gpu, max_sampled_used_bytes=total - free)


def shadows(arm, delay, rows, r):
    active = arm in ("Es", "Xp")
    steps = r["ticks"] - delay
    for name, required in (("shadow_ms", active), ("es_verification_ms", arm == "Es")):
        stat = r[name]
        if not required:
            check(stat is None, name)
            continue
        fields(stat, n=steps)
        check(all(real(stat[k]) for k in ("p50_ms", "p99_ms", "max_ms", "mean_ms", "total_ms"))
              and stat["p50_ms"] <= stat["p99_ms"] <= stat["max_ms"] <= stat["total_ms"]
              and 0 < stat["mean_ms"] <= stat["max_ms"] + 1e-9
              and math.isclose(steps * stat["mean_ms"], stat["total_ms"]), name)
    counts = dict.fromkeys(CLOCKS, 0)
    for row in rows:
        t, n = row["telemetry"], row["logical_frames"]
        check(("native_images" in t) == (arm == "Es") and ("shadow_rollouts" in t) == active
              and ("shadow_frames" in t) == active, "tipo de proyección")
        if not active:
            continue
        fields(t, shadow_frames=n)
        clocks = t["shadow_rollouts"]
        early = clocks["early_terminal"]
        check(all(integer(clocks[k]) for k in CLOCKS)
              and early <= clocks["terminal"] <= clocks["total"] == n
              and early <= n * delay - clocks["native_steps"] <= early * (delay - 1), "pasos nativos")
        for k in CLOCKS:
            counts[k] += clocks[k]
        timing = r["shadow_ms"]
        check(all(real(t["shadow_ms_" + k]) for k in ("p50", "p99", "total"))
              and t["shadow_ms_p50"] <= t["shadow_ms_p99"] <= t["shadow_ms_total"]
              <= timing["total_ms"] * (1 + 1e-9), "latencia de proyección")
        if n == steps:
            check(all(math.isclose(t["shadow_ms_" + k], timing[k + "_ms"])
                      for k in ("p50", "p99", "total")), "latencia del carril más largo")
        if arm == "Es":
            images = t["native_images"]
            fields(images, method="checkpoint/full/v1", pairs=n, projected=images["reference"])
            check(re.fullmatch("[0-9a-f]{64}", images["reference"]["original"]), "huella nativa")
    fields(r, shadow_steps=counts["total"])
    return counts if active else None


def lane_record(evidence, path, cell, a, row, normalized, lane, delay):
    seed, port = cell["seed0"] + lane, 1 + lane % 2
    t, frames = row["telemetry"], row["physical_frames"]
    n = frames - delay
    check(integer(frames, delay + 1) and integer(row["frames"], 1) and type(row["timeout"]) is bool
          and real(row["wall_s"]) and 0 < row["wall_s"] <= a["wall_s"]
          and integer(row["fallback_frames"]) and row["fallback_frames"] <= n and integer(row["wm_fail"])
          and (not row["wm_fail"] or row["fallback_frames"])
          and re.fullmatch("[0-9a-f]{64}", row["traj_hash"]), "duración o contadores de partida")
    roles = t["rng_roles"]
    check(set(roles) == ({"policy"} if cell["rival_id"] == "plat" else {"policy", "rival"})
          and all(re.fullmatch("[0-9a-f]{64}", v) for v in roles.values()), "roles RNG")
    fields(row, seed=seed, status="ok", sim=True, a_port=port, logical_frames=n, es_mismatch_frames=0,
           attempt_id=a["attempt_id"], rng_sig=sha(roles), **pick(cell, "a b a_char b_char exec_mode rival_delay ucf"))
    keys = "stage seed a_port frames timeout logical_frames physical_frames status attempt_id fallback_frames "
    keys += "fallback_action wm_fail rng_sig es_mismatch_frames traj_hash wall_s telemetry"
    fields(normalized, schema="dwm-row/1", cell_id=a["cell_id"], jobs_concurrent=1, bot_port=port,
           pair_id=f'{cell["pair_group"]}:{cell["block"]}:{seed}', **pick(row, keys),
           a_sha=cell["ckpt_sha"], b_sha=cell["rival_sha"],
           **pick(cell, "arm exp_id rival_id rival_delay design_D delay_D exec_mode code_rev orientation block "
                        "a b a_char b_char ckpt_sha rival_sha module_sha data_sha "
                        "pair_group block_mode campaign_seed workers lanes ucf adapter_rev sim_rev"))
    game = pick(row, "seed stage a_port frames physical_frames logical_frames wall_s timeout")
    if "shadow_rollouts" in t:
        game["shadow_rollouts"] = t["shadow_rollouts"]
    equal(a["games"][lane], game, "partida del perfil")
    sampled = selected(seed)
    fields(t, sampled=sampled, telemetry_rate=1 / 8, observed_frames=n, recovery_frames=frames,
           sampled_frames=n if sampled else 0, cmd_reference_frames=n if sampled else 0,
           fallback_frames=row["fallback_frames"], stick_transitions=n - 1)
    check(real(t["wm_ms_p50"]) and real(t["wm_ms_p99"]) and t["wm_ms_p50"] <= t["wm_ms_p99"]
          and ("detail" in t) == sampled, "latencias y selección de carril")
    if sampled:
        return detail(evidence, path, row, lane, delay)
    fields(t, cmd_agree_d0=None, anim_acc_self=None, anim_acc_opp=None, pos_rmse_self=None, pos_rmse_opp=None)
    return None


def attempt(e, root, cell, key, a, journal, normalized, contract_sha):
    history = [(v["attempt_id"], v["status"]) for v in journal]
    check(history in ([(1, "COMPLETE")], [(1, "FAILED"), (2, "COMPLETE")]), "historial del intento")
    last, number = journal[-1], len(journal)
    fields(last, exit_code=0, attempt_id=number, thermal=a["thermal"])
    path = root / key / f"attempt-{number}"
    files = {"manifest.json", "results.jsonl", "summary.json", "worker.pid", "worker.exit", "thermal.json"}
    files.update(x.name for x in path.glob("telemetry-*.json.gz"))
    if (path / "worker.log").exists():
        files.add("worker.log")
    hashes = {name: digest(e.read(path / name)) for name in sorted(files)}
    equal(last["hashes"], hashes, "huellas del intento completo")
    manifest = e.doc(path / "manifest.json")
    fields(manifest, cell=cell, cell_id=key, attempt_id=number, jobs=1,
           **pick(cell, "exec_mode code_rev adapter_rev data_sha rival_sha rng sim_rev module_sha"))
    fields(manifest["env_info"], workers=1, jobs=1)
    check(manifest["host"] and manifest["utc"] and manifest["env_info"]["nvidia_smi"], "entorno del intento")
    data = dict(manifest_sha256=sha(manifest), exit_code=0, thermal=a["thermal"])
    equal(e.doc(path / "thermal.json"), dict(data=data, sha256=sha(data)), "sello térmico")
    thermal(a["thermal"])
    summary = e.doc(path / "summary.json")
    rows = sorted(map(parse, e.read(path / "results.jsonl").splitlines()), key=lambda x: x["seed"])
    r, n = summary["resources"], cell["games"]
    check(len(rows) == len(a["games"]) == len(normalized) == n, "tamaño del lote")
    if n == 48:
        counts = Counter((row["stage"], row["a_port"]) for row in rows)
        check(len(counts) == 12 and set(counts.values()) == {4}, "equilibrio de escenarios y puertos")
    frames = [row["physical_frames"] for row in rows]
    total, play, load = sum(frames), summary["wall_s"], summary["load_s"]
    check(real(play) and play > 0 and real(load), "duración del lote")
    resources(r, cell, frames, play, load)
    check(e.read(path / "worker.pid") == f'{r["pid"]}\n'.encode() and e.read(path / "worker.exit") == b"0\n",
          "PID o salida del trabajador")
    fields(summary, schema="dwm-cell-summary/1", cell_id=key, attempt_id=number, games=n, frames=total,
           fps=total / play, contract_sha256=contract_sha, manifest_sha256=sha(manifest),
           results_sha256=hashes["results.jsonl"], rng_sig={str(x["seed"]): x["rng_sig"] for x in rows},
           exec_mode="sim-tape", rival_delay=cell["rival_delay"])
    if cell["rival_id"] == "plat":
        fields(summary["remote"], name="plat", sha256=cell["rival_sha"], delay=21, seed=20144,
               batch=n, seats=[[i, 2 - i % 2] for i in range(n)])
    else:
        fields(summary, remote=None)
    delay = 0 if cell["arm"] == "E-full" else cell["delay_D"]
    fields(a, cell_id=key, attempt_id=number, n=n, summary_sha256=sha(summary), manifest_sha256=sha(manifest),
           results_sha256=hashes["results.jsonl"], physical_frames=total, mean_frames_per_game=total / n,
           median_frames_per_game=median(frames), wall_s=play, load_s=load, fps=total / play,
           fps_including_load=total / (play + load), fps_measured=total / r["measured_s"], resources=r,
           shadow_rollouts=shadows(cell["arm"], delay, rows, r), shadow_ms=r["shadow_ms"],
           es_verification_ms=r["es_verification_ms"],
           **pick(cell, "arm design_D delay_D rival_id rival_delay seed0 workers lanes exec_mode"))
    details = []
    for lane, row in enumerate(rows):
        meta = lane_record(e, path, cell, a, row, normalized[lane], lane, delay)
        if meta:
            details.append(meta)
    check({d["file"] for d in details} == {x for x in files if x.startswith("telemetry-")}, "inventario de carriles")
    steps = max((d["frames"] for d in details), default=0)
    counted = sum(d["frames"] for d in details)
    reference = dict(batch_size=n, sampled_seats=len(details), model_loaded=bool(details),
                     model_steps=steps, model_rows=n * steps, reference_frames=counted,
                     padding_rows=n * steps - counted, delay=delay, temperature=1.0)
    fields(summary["observers"], reference=reference, simlog=None)
    return dict(reference=reference, details=details, summary_sha256=sha(summary))


def campaign(e, exp, profile):
    smoke = exp == SMOKE
    n, start, mode = (8, 20008, "smoke8") if smoke else (48, 20144, "B48")
    expected = {("A", "base")} if smoke else set(PANEL)
    count = n * len(expected)
    archive, root = e.exp / exp, e.runs / exp
    fields(profile, exp_id=exp, games=count, code_rev=REV)
    e.seal(archive, "contract", "contract.json")
    e.seal(archive, "PREREG", "prereg.json", "PREREG.md")
    e.seal(archive, "telemetry", "telemetry.json")
    names = (*ARCHIVE, "contract.json", "contract.sha256", "PREREG.md", "prereg.json",
             "PREREG.sha256", "analysis.json", "REPORT.md")
    equal(profile["sha256"], {k: digest(e.read(archive / k)) for k in names}, "inventario técnico")
    for name in ARCHIVE:
        check(e.read(archive / name) == e.read(root / name), "archivo y supervisor distintos")
    contract, prereg = (e.doc(archive / name) for name in ("contract.json", "prereg.json"))
    cells, checksum = contract["cells"], sha(contract)
    fields(contract, schema="dwm-campaign/1", exp_id=exp, campaign_seed=1, code_rev=REV, pair_group=exp,
           arms=sorted({arm for arm, _ in expected}))
    fields(prereg, schema="dwm-prereg/1", exp_id=exp, campaign_seed=1, pair_group=exp, code_rev=REV,
           games=count, contract_sha=checksum, analysis_inputs={exp: checksum}, contrasts=[], arms=contract["arms"])
    equal(e.doc(archive / "manifest.json"), dict(contract=contract, sha256=checksum, jobs=1), "manifiesto")
    check(len(cells) == len(profile["cells"]) == len(expected)
          and {(c["arm"], c["rival_id"]) for c in cells.values()} == expected, "panel R3")
    for key, c in cells.items():
        check(sha(c) == key and c["a"].startswith("present:")
              and re.fullmatch("[0-9a-f]{64}", c["worker_rev"]), "identidad de celda")
        d = 6 if c["rival_id"] == "base" else 12
        fields(c, exp_id=exp, code_rev=REV, inventory_sha256=INVENTORY, sim_binary_sha=BINARY,
               execution_site="RunPod-RTX4090", campaign_seed=1, seed0=start, block=start, block_mode=mode,
               games=n, lanes=n, workers=1, orientation="AB", split="technical", telemetry=True, simlog=False,
               exec_mode="sim-tape", pair_group=exp, seed_group=exp, own=1, ucf=True, design_D=d, delay_D=d,
               rival_delay={"base": 6, "plat": 21, "arena": 0}[c["rival_id"]])
        fields(c["request"], arm=c["arm"], rival=c["rival_id"], d=d, mode=mode, start=start,
               split="technical", orientation="AB", own=1, seed=0, world_seed=0, character="FOX", selector="sample")
        remote = c["rival_id"] == "plat"
        fields(c["rng"], algorithm="Philox", campaign_seed=1, batch=n, roles=["policy", "rival", "q", "telemetry"],
               remote_batch_seed=start if remote else None, remote_batch_order=list(range(n)) if remote else [])
    revisions = {c["worker_rev"] for c in cells.values()}
    check(len(revisions) == 1, "revisión variable del trabajador")
    attempts = [parse(line) for line in e.read(root / "attempts.jsonl").splitlines()]
    check(all(x["exp_id"] == exp and integer(x["attempt_id"], 1) and x["cell_id"] in cells
              for x in attempts), "intento ajeno")
    rows = [parse(line) for line in e.read(root / "rows.jsonl").splitlines()]
    check(len(rows) == count and b"".join(canonical(x) + b"\n" for x in rows) == e.read(root / "rows.jsonl"),
          "archivo de partidas")
    table, audit = [], {}
    for i, (key, c) in enumerate(cells.items()):
        a = profile["cells"][i]
        journal = [x for x in attempts if x["cell_id"] == key]
        try:
            audit[key] = attempt(e, root, c, key, a, journal, rows[n * i:n * (i + 1)], checksum)
        except (ValueError, KeyError, TypeError, OSError, IndexError) as err:
            raise ValueError(f"{exp} {PANEL[c['arm'], c['rival_id']]} {err}") from err
        table.append(dict(**pick(a, "cell_id arm rival_id design_D rival_delay n physical_frames wall_s load_s "
                                    "summary_sha256"), batch_fps=a["fps"]))
    archive_sha = {k: profile["sha256"][k] for k in ARCHIVE}
    rows_sha = archive_sha["rows.jsonl"]
    equal(e.doc(archive / "analysis.json"), dict(exp_id=exp, contract_sha=checksum, prereg_sha=sha(prereg),
          games=count, pair_group=exp, cells=table, contrasts={}, archive_sha=archive_sha,
          rows_sha=rows_sha, input_sha={exp: rows_sha}), "análisis técnico")
    sampled = sum(len(v["details"]) for v in audit.values())
    reference = sum(v["reference"]["reference_frames"] for v in audit.values())
    telemetry = e.doc(archive / "telemetry.json")
    equal(telemetry, dict(schema="dwm-telemetry-audit/1", exp_id=exp, contract_sha256=checksum,
                          cells=audit, sampled_games=sampled, reference_frames=reference), "auditoría de carriles")
    return dict(contract_sha256=checksum, worker_rev=next(iter(revisions)), rows_sha256=rows_sha, telemetry_sha256=sha(telemetry),
                sampled_games=sampled, reference_frames=reference, **aggregate(profile["cells"]))


def aggregate(cells):
    n = sum(c["n"] for c in cells)
    frames = sum(c["physical_frames"] for c in cells)
    play = math.fsum(c["wall_s"] for c in cells)
    load = math.fsum(c["load_s"] for c in cells)
    wait = math.fsum(c["thermal"]["before"]["wait_s"] for c in cells)
    records = [c["resources"] for c in cells]
    return dict(games=n, physical_frames=frames, mean_frames_per_game=frames / n, preflight_wait_s=wait,
                measured_plus_wait_s=math.fsum(r["measured_s"] for r in records) + wait, wall_s=play,
                load_s=load, fps=frames / play, fps_including_load=frames / (play + load),
                max_rss_bytes=max(r["rss_budget_bytes"] for r in records),
                max_cuda_reserved_bytes=max(r["gpu"]["reserved_peak_bytes"] for r in records),
                min_global_free_bytes=min(r["gpu"]["min_sampled_free_bytes"] for r in records))


def reference(a):
    r, th = a["resources"], a["thermal"]
    gpu, ticks = r["gpu"], r["ticks"]
    return dict(**pick(a, "cell_id summary_sha256 arm n fps load_s shadow_ms es_verification_ms"),
                opponent=a["rival_id"], d=a["design_D"], mean=a["mean_frames_per_game"],
                median=a["median_frames_per_game"], ticks=ticks, occupancy=a["physical_frames"] / (a["n"] * ticks),
                play_s=a["wall_s"], other_s=r["measured_s"] - (a["wall_s"] + a["load_s"]),
                wait_s=th["before"]["wait_s"], thermal_window_verified=th["before"]["confirmed"],
                thermal_sw_us=th["delta_sw_us"], thermal_hw_us=th["delta_hw_us"], rss_bytes=r["rss_budget_bytes"],
                reserved_bytes=gpu["reserved_peak_bytes"], min_gpu_free_bytes=gpu["min_sampled_free_bytes"],
                pid_vram_bytes=gpu["pid_vram_sampled_peak_bytes"])


# Recuento independiente de 05 y 08. Las columnas indican partidas por proxy.
PROXIES = ("Arena", "Base", "plat", "E-full", "E-matched", "Xp")
GAMES = {
    "F0a": (192, 0, 0, 96), "F0b": (96, 0, 0, 48), "F0c": (0, 0, 192),
    "SIM-TRAJ": (0, 216, 216), "F3a": (96, 0, 0, 96, 192, 192),
    "F4a": (144, 144), "F3b": (576, 576),
    "F3a-q": (0, 0, 0, 0, 0, 192), "F3a-amp": (96, 0, 0, 0, 0, 96),
    "F3b-amp": (192, 192), "F3b-alt": (96, 96),
    "F4b": (144, 528), "F4c": (96, 288), "F4d": (96, 288), "F4e": (0, 144), "F4f-eval": (96, 96),
    "F5-1": (720, 720), "F5-2": (0, 864, 864), "F5-3": (0, 0, 2736), "F5-N2": (0, 96),
    "F6-1 (5)": (0, 0, 3648), "F6-1 (+1)": (0, 0, 576), "F6-C": (0, 0, 2736),
    "F6-2": (0, 0, 384), **{f"F6-R ({i})": (0, 0, 384 * i) for i in (5, 6, 7)},
    "Curva de S": (0, 0, 912), **{f"F5-Y ({i})": (0, 0, i) for i in (2000, 2500)},
}


def scenarios():
    first = ["F0a", "F0b", "F0c", "SIM-TRAJ", "F3a", "F4a", "F3b"]
    extra = ["F3a-q", "F3a-amp", "F3b-amp", "F3b-alt"]
    f4 = ["F4b", "F4c", "F4d", "F4e", "F4f-eval"]
    f5 = ["F5-1", "F5-2", "F5-3"]
    core = first + f4[:2] + f5 + ["F6-1 (5)", "F6-C"]
    full = core + f4[2:]
    expanded = full + ["F5-N2", "F6-1 (+1)", "F6-2", "F6-R (7)", "F5-Y (2000)", "Curva de S"]
    return {
        "F0a–c": (624, first[:3]), "Campaña 1": (3072, first), "Ampliaciones de Campaña 1": (960, extra),
        "F4b y F4c": (1056, f4[:2]), "F4b–f": (1776, f4), "F4b–e": (1584, f4[:-1]),
        "F5-1/2/3": (5904, f5), "F6-1 (6)": (4224, ["F6-1 (5)", "F6-1 (+1)"]),
        "Núcleo Fox": (16416, core), "Tabla Fox": (17136, full), "Tabla Fox con N2": (17232, full + ["F5-N2"]),
        "Ampliado": (23792, expanded), "Ampliado con extensiones": (24752, expanded + extra),
    }


def seconds(items):
    values = {k: math.fsum(item[k] for item in items) for k in (
        "play_s", "load_s", "other_s", "wait_s", "historical_s", "full_clock_s", "full_ticks_s", "equal_batch_time_s")}
    values["total_s"] = math.fsum(values[k] for k in ("play_s", "load_s", "other_s", "wait_s"))
    return dict(values, games=sum(x["games"] for x in items), launches=sum(x["launches"] for x in items))


def costs(p, doc):
    refs = {PANEL[c["arm"], c["rival_id"]]: reference(c) for c in p["cells"]}
    fields(doc, schema="dwm-costs/1", profile_sha256=sha(p), code_rev=REV, jobs=1, reference_frames=23694,
           timer_frames=28923, frames=p["aggregate"]["physical_frames"], fps=p["aggregate"]["fps"],
           max_rss_bytes=p["max_rss_bytes"], required_ram_bytes=p["memory_budget_bytes"],
           references=refs, smoke=reference(p["smoke"]["cells"][0]))
    panels = {}
    for name, vector in GAMES.items():
        weights = {label: n for label, n in zip(PROXIES, vector) if n}
        parts = []
        for label, games in weights.items():
            ref = refs[label]
            launches = 12 if name == "SIM-TRAJ" else (games + 47) // 48
            parts.append(dict(games=games, launches=launches, play_s=games * ref["play_s"] / 48,
                              load_s=launches * ref["load_s"], wait_s=launches * ref["wait_s"],
                              other_s=launches * ref["other_s"], historical_s=games * 23694 / ref["fps"],
                              full_clock_s=games * 28923 / ref["fps"],
                              full_ticks_s=launches * 28923 * ref["play_s"] / ref["ticks"],
                              equal_batch_time_s=launches * ref["play_s"]))
        panels[name] = dict(weights=weights, **seconds(parts))
    equal(doc["panels"], panels, "costes por panel")
    totals = {}
    for name, (count, names) in scenarios().items():
        totals[name] = dict(panels=names, **seconds([panels[k] for k in names]))
        check(totals[name]["games"] == count and len(set(names)) == len(names), name)
    equal(doc["totals"], totals, "costes por escenario")
    return {k: pick(v, "games launches total_s") for k, v in totals.items()}


def audit(e):
    for exp in (SMOKE, PROFILE):
        fields(e.doc(e.runs / exp / "state.json"), state="complete")
    root = e.exp / PROFILE
    e.seal(root, "profile", "profile.json")
    e.seal(root, "COSTES_05_08", "COSTES_05_08.json", "COSTES_05_08.md")
    p, c = e.doc(root / "profile.json"), e.doc(root / "COSTES_05_08.json")
    fields(p, schema="dwm-profile/1", jobs=1)
    smoke = campaign(e, SMOKE, p["smoke"])
    profile = campaign(e, PROFILE, p)
    check(smoke["worker_rev"] == profile["worker_rev"], "revisión distinta entre campañas")
    cells = p["cells"]
    gpus = [a["resources"]["gpu"] for a in cells]
    check(len({(g["index"], g["name"], g["total_bytes"]) for g in gpus}) == 1, "dispositivo variable")
    groups = {arm: aggregate([a for a in cells if a["arm"] == arm]) for arm, _ in PANEL}
    fields(p, aggregate=aggregate(cells), by_arm=groups, max_rss_bytes=profile["max_rss_bytes"],
           reserve_bytes=2 * 1024**3, memory_budget_bytes=profile["max_rss_bytes"] + 2 * 1024**3,
           pid_vram_complete=all(g["pid_vram_sampled_peak_bytes"] is not None for g in gpus))
    totals = costs(p, c)
    e.verify()
    return dict(schema="dwm-independent-profile/1", code_rev=REV, inventory_sha256=INVENTORY, sim_binary_sha=BINARY,
                profile_sha256=sha(p), costs_sha256=sha(c), costs_md_sha256=e.hashes[root / "COSTES_05_08.md"],
                smoke=smoke, profile=profile, required_ram_bytes=p["memory_budget_bytes"],
                pid_vram_complete=p["pid_vram_complete"], panels=len(GAMES), totals=totals,
                shadow={a["arm"]: pick(a, "shadow_ms shadow_rollouts es_verification_ms")
                        for a in cells if a["arm"] in ("Es", "Xp")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guardar", action="store_true", help="guardar la evidencia técnica en experiments/F0")
    args = parser.parse_args()
    evidence = Evidence()
    result = audit(evidence)
    data = canonical(result)
    if args.guardar:
        path = evidence.exp / "F0" / f"auditoria_perfil_{digest(data)}.json"
        check(path.resolve() == path, "destino enlazado")
        try:
            with path.open("xb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
        except FileExistsError:
            pass
        check(evidence.read(path) == data, "evidencia previa incompatible")
    print(canonical(dict(sha256=digest(data), **result)).decode())


if __name__ == "__main__":
    main()
