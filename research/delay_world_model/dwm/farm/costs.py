"""Translate the seven F0 measurements into the game counts of 05 and 08.

Only counts and the completed F0 profiles enter these scenarios. No future
campaign, model, split, delay or rival is constructed or consulted.
"""
from __future__ import annotations

import argparse
import math
import statistics

from dwm.farm import integrity
from dwm.farm.profile import EXP, PROFILES, validate_local
from dwm.farm.sites import WSL_PROFILE
from dwm.registry.records import canonical, sha

HISTORICAL = 23694
TIMER = 28923

# Labels name actual measured cells. Each key is (policy, opponent).
LABELS = {
    ("A", "arena"): "Arena", ("A", "base"): "Base", ("A", "plat"): "plat",
    **{(a, "arena"): a for a in ("E-full", "E-matched", "Es", "Xp")},
}

# Number of games per proxy. Only SIM-TRAJ has a known 24/12 shape. Yoshi
# numbers are planning equivalents, independent of the historical protocol.
PANELS = {
    "F0a": {"E-full": 96, "Arena": 192},
    "F0b": {"E-full": 48, "Arena": 96},
    "F0c": {"plat": 192},
    "SIM-TRAJ": {"Base": 216, "plat": 216},
    "F3a": {"Arena": 96, "E-full": 96, "E-matched": 192, "Xp": 192},
    "F4a": {"Arena": 144, "Base": 144},
    "F3b": {"Arena": 576, "Base": 576},
    "F3a-q": {"Xp": 192},
    "F3a-amp": {"Xp": 96, "Arena": 96},
    "F3b-amp": {"Arena": 192, "Base": 192},
    "F3b-alt": {"Arena": 96, "Base": 96},
    "F4b": {"Arena": 144, "Base": 528},
    "F4c": {"Arena": 96, "Base": 288},
    "F4d": {"Arena": 96, "Base": 288},
    "F4e": {"Base": 144},
    "F4f-eval": {"Arena": 96, "Base": 96},
    "F5-1": {"Arena": 720, "Base": 720},
    "F5-2": {"Base": 864, "plat": 864},
    "F5-3": {"plat": 2736},
    "F5-N2": {"Base": 96},
    "F6-1 (5)": {"plat": 3648},
    "F6-1 (+1)": {"plat": 576},
    "F6-C": {"plat": 2736},
    "F6-2": {"plat": 384},
    "F6-R (5)": {"plat": 1920},
    "F6-R (6)": {"plat": 2304},
    "F6-R (7)": {"plat": 2688},
    "Curva de S": {"plat": 912},
    "F5-Y (2000)": {"plat": 2000},
    "F5-Y (2500)": {"plat": 2500},
}

_C1 = ("F0a", "F0b", "F0c", "SIM-TRAJ", "F3a", "F4a", "F3b")
_EXTRA = ("F3a-q", "F3a-amp", "F3b-amp", "F3b-alt")
_F4 = ("F4b", "F4c", "F4d", "F4e", "F4f-eval")
_F5 = ("F5-1", "F5-2", "F5-3")
_CORE = _C1 + _F4[:2] + _F5 + ("F6-1 (5)", "F6-C")
_FULL = _CORE + _F4[2:]
_N2 = _FULL + ("F5-N2",)
_EXPANDED = _N2 + ("F6-1 (+1)", "F6-2", "F6-R (7)", "F5-Y (2000)", "Curva de S")
TOTALS = {
    "F0a–c": (_C1[:3], 624),
    "Campaña 1": (_C1, 3072),
    "Ampliaciones de Campaña 1": (_EXTRA, 960),
    "F4b y F4c": (_F4[:2], 1056),
    "F4b–f": (_F4, 1776),
    "F4b–e": (_F4[:-1], 1584),
    "F5-1/2/3": (_F5, 5904),
    "F6-1 (6)": (("F6-1 (5)", "F6-1 (+1)"), 4224),
    "Núcleo Fox": (_CORE, 16416),
    "Tabla Fox": (_FULL, 17136),
    "Tabla Fox con N2": (_N2, 17232),
    "Ampliado": (_EXPANDED, 23792),
    "Ampliado con extensiones": (_EXPANDED + _EXTRA, 24752),
}


def _reference(cell):
    n = cell["n"]
    frames = [g["physical_frames"] for g in cell["games"]]
    wall = cell["wall_s"]
    if (n != len(frames) or not frames or min(frames) <= 0 or sum(frames) != cell["physical_frames"]
            or not math.isclose(cell["median_frames_per_game"], statistics.median(frames), rel_tol=0)
            or not math.isfinite(wall) or wall <= 0 or cell["fps"] != sum(frames)/wall):
        raise ValueError("inconsistent profile frames or rate")
    r, thermal = cell["resources"], cell["thermal"]
    if r["ticks"] != max(frames) or thermal is None:
        raise ValueError("unverified wall or launch accounting")
    wait, load = thermal["before"]["wait_s"], cell["load_s"]
    other = r["measured_s"] - (wall + load)
    if not all(math.isfinite(x) and x >= 0 for x in (wait, load, other)):
        raise ValueError("invalid load, wait or overhead")
    return dict(cell_id=cell["cell_id"], summary_sha256=cell["summary_sha256"],
                arm=cell["arm"], opponent=cell["rival_id"], n=n, d=cell["design_D"],
                mean=sum(frames)/n, median=cell["median_frames_per_game"], ticks=max(frames),
                occupancy=sum(frames)/(n*max(frames)), fps=cell["fps"], play_s=wall, load_s=load,
                other_s=other, wait_s=wait, thermal_window_verified=thermal["before"]["confirmed"],
                thermal_sw_us=thermal["delta_sw_us"], thermal_hw_us=thermal["delta_hw_us"],
                rss_bytes=r["rss_budget_bytes"], reserved_bytes=r["gpu"]["reserved_peak_bytes"],
                pid_vram_bytes=r["gpu"]["pid_vram_sampled_peak_bytes"], shadow_ms=r["shadow_ms"],
                es_verification_ms=r["es_verification_ms"], min_gpu_free_bytes=r["gpu"]["min_sampled_free_bytes"])


def _cost(name, weights, refs):
    pieces = []
    for label, n in weights.items():
        ref = refs[label]
        runs = 12 if name == "SIM-TRAJ" else math.ceil(n / 48)
        pieces.append(dict(
            games=n, launches=runs, play_s=n * ref["play_s"] / 48, load_s=runs * ref["load_s"],
            other_s=runs * ref["other_s"], wait_s=runs * ref["wait_s"],
            historical_s=n * HISTORICAL / ref["fps"], full_clock_s=n * TIMER / ref["fps"],
            full_ticks_s=runs * TIMER * ref["play_s"] / ref["ticks"],
            equal_batch_time_s=runs * ref["play_s"]))
    return dict(weights=weights, **_sum(pieces))


def _sum(pieces):
    result = {k: math.fsum(p[k] for p in pieces) for k in (
        "play_s", "load_s", "other_s", "wait_s", "historical_s", "full_clock_s", "full_ticks_s",
        "equal_batch_time_s")}
    result["games"] = sum(p["games"] for p in pieces)
    result["launches"] = sum(p["launches"] for p in pieces)
    result["total_s"] = math.fsum(result[k] for k in ("play_s", "load_s", "other_s", "wait_s"))
    return result


def estimate(data):
    exp = data.get("exp_id", EXP)
    if exp not in PROFILES or data["smoke"].get("exp_id", PROFILES[exp]) != PROFILES[exp]:
        raise ValueError("unexpected technical cohort")
    if exp == WSL_PROFILE:
        validate_local(data)
    if (data["schema"] != "dwm-profile/1" or data["jobs"] != 1 or data["games"] != 336
            or data["smoke"]["games"] != 8 or len(data["cells"]) != 7
            or len(data["smoke"]["cells"]) != 1 or any(c["n"] != 48 for c in data["cells"])):
        raise ValueError("cost scenarios require the complete B48 profile")
    refs = {LABELS[c["arm"], c["rival_id"]]: _reference(c) for c in data["cells"]}
    if (set(refs) != set(LABELS.values()) or data["smoke"]["cells"][0]["n"] != 8
            or any(r["d"] != (6 if k == "Base" else 12) for k, r in refs.items())):
        raise ValueError("missing reference panel")
    panels = {k: _cost(k, v, refs) for k, v in PANELS.items()}
    totals = {}
    for k, (names, games) in TOTALS.items():
        total = _sum([panels[name] for name in names])
        if total["games"] != games or len(names) != len(set(names)):
            raise ValueError("scenario differs from R3 game budget")
        totals[k] = dict(total, panels=list(names))
    all_frames = sum(c["physical_frames"] for c in data["cells"])
    total_wall = math.fsum(c["wall_s"] for c in data["cells"])
    result = dict(fps=all_frames/total_wall, frames=all_frames, schema="dwm-costs/1", profile_sha256=sha(data),
                  code_rev=data["code_rev"], jobs=1, reference_frames=HISTORICAL, timer_frames=TIMER,
                  max_rss_bytes=data["max_rss_bytes"], required_ram_bytes=data["memory_budget_bytes"],
                  references=refs, panels=panels, totals=totals, smoke=_reference(data["smoke"]["cells"][0]))
    if exp == WSL_PROFILE:
        result.update(exp_id=exp, smoke_exp_id=PROFILES[exp], site=data["site"], site_sha256=data["site_sha256"])
    return result



def _display(value, decimals=2):
    if value is None:
        return "s/d"
    return f"{value:.{decimals}f}".replace(".", ",")


def _line(items):
    return "| " + " | ".join(map(str, items)) + " |"


def _table(headers):
    return [_line(headers), _line(["---"] + ["---:"] * (len(headers) - 1))]


def _cell_times(name, row):
    return _line([name, row["games"], row["launches"], *(
        _display(row[k] / 3600, 3) for k in (
            "play_s", "load_s", "other_s", "wait_s", "total_s",
            "historical_s", "full_clock_s", "full_ticks_s", "equal_batch_time_s"))])


def render(doc):
    reference = doc["references"]
    cells = [("Humo", doc["smoke"]), *sorted(reference.items())]
    gib = 1024**3
    exp = doc.get("exp_id", EXP)
    site = []
    if exp == WSL_PROFILE:
        site = [f'La medición de WSL corresponde a {doc["site"]["local_site"]["gpu"]}. '
                f'El humo «{doc["smoke_exp_id"]}» y los siete lotes comparten la firma '
                f'`{doc["site_sha256"]}`.', ""]
    lines = [
        "# Enmienda de tiempos de 05 y 08", "",
        f'Perfil «{exp}» con SHA-256 `{doc["profile_sha256"]}`. '
        f'Revisión `{doc["code_rev"]}`.', "",
        *site,
        "## Mediciones técnicas", "",
        f'Los siete lotes B48 sumaron {doc["frames"]} frames físicos en 336 partidas. '
        f'La tasa conjunta fue de {_display(doc["fps"])} frames por segundo, con un trabajo simultáneo. '
        "El humo de ocho partidas se indica por separado. Ambos ensayos quedan fuera de las proyecciones.", "",
        *_table(["Referencia", "Brazo", "Rival", "D diseño", "n", "Media", "Mediana", "Máximo",
                 "Ocupación (%)", "f/s", "Juego (s)", "Carga (s)", "Resto (s)", "Espera (s)"]),
    ]
    for name, row in cells:
        lines.append(_line([name, row["arm"], row["opponent"], row["d"], row["n"],
                            _display(row["mean"]), _display(row["median"], 1), row["ticks"],
                            _display(row["occupancy"] * 100), _display(row["fps"]),
                            *(_display(row[k]) for k in ("play_s", "load_s", "other_s", "wait_s"))]))
    lines += [
        "", "La media, la mediana y el máximo se dan en frames por partida. La ocupación es la suma "
        "de frames dividida por el producto de carriles y ticks del lote. Un solo carril puede fijar "
        "la duración del lote. El resto recoge el tiempo instrumentado fuera del juego y la carga. "
        "La espera se mide antes del proceso.", "",
        f'La reserva de RAM de JOBS=1 suma 2 GiB al máximo de RSS de '
        f'{_display(doc["max_rss_bytes"]/gib)} GiB y exige {_display(doc["required_ram_bytes"]/gib)} GiB. '
        "La RSS incluye la cota del auxiliar. La reserva CUDA de PyTorch puede estar incluida en la VRAM "
        "muestreada por PID. Los mínimos libres son globales. «s/d» indica ausencia de medida.", "",
        *_table(["Referencia", "RSS (GiB)", "CUDA reservada (GiB)", "VRAM PID (GiB)",
                 "Libre mín. (GiB)", "Espera verificada", "Limitación SW (s)", "Limitación HW (s)"]),
    ]
    for name, r in cells:
        lines.append(_line([name, *(_display(r[k]/gib if r[k] is not None else None) for k in (
            "rss_bytes", "reserved_bytes", "pid_vram_bytes", "min_gpu_free_bytes")),
            "sí" if r["thermal_window_verified"] else "no",
            *(_display(r[k]/1e6 if r[k] is not None else None) for k in ("thermal_sw_us", "thermal_hw_us"))]))
    lines += [
        "", "Los contadores térmicos cubren todo el dispositivo. El tiempo perdido durante la partida "
        "ya está incluido en el bucle de juego. Las latencias siguientes se miden una vez por lote y decisión.", "",
        *_table(["Operación", "Muestras", "Media (ms)", "P50 (ms)", "P99 (ms)", "Total (s)"]),
    ]
    for name, r in cells:
        for key, label in (("shadow_ms", "sombra"), ("es_verification_ms", "cotejo")):
            t = r[key]
            if t is not None:
                lines.append(_line([f"{name} · {label}", t["n"], _display(t["mean_ms"]),
                                    _display(t["p50_ms"]), _display(t["p99_ms"]), _display(t["total_ms"]/1000)]))
    lines += [
        "", "## Horas estimadas por escenario", "",
        "Para cada referencia se multiplica el número de partidas por el tiempo de juego del lote dividido "
        "por 48. Esto conserva juntos el ritmo y la duración observada. Se añade una carga, el resto del "
        "tiempo instrumentado y la espera por arranque. El total suma estas cuatro partidas de tiempo. "
        "Las últimas cuatro columnas ofrecen alternativas solo para el juego y no se añaden al total.", "",
        "- «23.694» y «28.923» fijan una duración común por partida y conservan la tasa del lote de referencia.",
        "- «Reloj» conserva los segundos por tick del lote y supone 28.923 ticks por arranque.",
        "- «Lote» mantiene el tiempo completo de un B48 aunque se usen menos carriles, por ejemplo "
        "en los 24 arranques de SIM-TRAJ de 24 y 12 partidas.", "",
        "Cada escenario suma los bloques indicados en el JSON adjunto. Algunos escenarios se solapan. "
        "La tabla ampliada supone 2.000 partidas de Yoshi y F6-R con siete semillas. "
        "El núcleo incluye F6-C y excluye las ramas condicionales de F4d a F4f y F5-N2.", "",
    ]
    header = _table(["Bloque", "Partidas", "Arranques", "Juego", "Carga", "Resto", "Espera",
                     "Total", "23.694", "28.923", "Reloj", "Lote"])
    lines += header + [_cell_times(name, doc["totals"][name]) for name in TOTALS]
    lines += ["", "## Horas por bloque", ""] + header
    lines += [_cell_times(name, doc["panels"][name]) for name in PANELS]
    lines += [
        "", "## Alcance", "",
        "Se aproxima el coste contra Arena con A a D12 y el reloj sin demora con E-full. "
        "Ea usa E-matched. Xz y Xq usan Xp. Es tiene medición propia. Contra Base se toma A a D6. "
        "Para los demás Phillip y para la pista Yoshi se emplea A contra plat como referencia de procesamiento. "
        "La duración de esos enfrentamientos sigue sin medirse.", "",
        "Las proyecciones son escenarios de planificación. Siguen sin medirse la inferencia de modelos "
        "futuros, el coste adicional de q, la escritura de SIM-TRAJ y los reintentos. Quedan fuera el "
        "entrenamiento, la recogida de DAgger, el banco, otras pruebas y Dolphin. Las diferencias entre "
        "escenarios no definen intervalos de confianza ni límites de tiempo garantizados.", "",
    ]
    return "\n".join(lines).encode("utf-8")


def publish(exp=EXP):
    from dwm.farm import profile

    if exp not in PROFILES:
        raise ValueError("unknown cost profile")
    root = integrity.experiment(exp)
    original = integrity.verified_bundle(root, "profile.sha256", ("profile.json",))
    data = profile.build(exp, root / "profile.json")
    if data.get("exp_id", EXP) != exp or canonical(data) != original["profile.json"]:
        raise ValueError("profile changed before projection")
    doc = estimate(data)
    files = {"COSTES_05_08.json": canonical(doc), "COSTES_05_08.md": render(doc)}
    integrity.sealed(root, "COSTES_05_08.sha256", files)
    if integrity.verified_bundle(root, "COSTES_05_08.sha256", tuple(files)) != files:
        raise ValueError("cost artifacts differ from calculation")
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", choices=tuple(PROFILES), default=EXP)
    result = publish(parser.parse_args().exp)
    print(canonical(dict(sha256=sha(result), profile_sha256=result["profile_sha256"],
                         core_hours=result["totals"]["Núcleo Fox"]["total_s"]/3600)).decode())
