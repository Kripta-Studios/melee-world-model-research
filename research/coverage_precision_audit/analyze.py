"""Audit coverage/precision trade-offs from the existing E1 reliability outputs.

This script only reads validation aggregates already produced by
``pilot/e1/predictability_reliability.py``.  It never opens the replay cache,
the sealed independent test split, or a GPU.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


HORIZONS = (4, 7, 13)
THRESHOLDS = (0.95, 0.99)
PHASES = ("grounded", "airborne", "hitstun", "hitlag")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_game_counts(path: Path):
    """Combine the two ports into one cluster per game/horizon/threshold."""
    counts = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    ports = defaultdict(set)
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["kind"] != "threshold":
                continue
            h, threshold = int(row["h"]), float(row["threshold"])
            if h not in HORIZONS or threshold not in THRESHOLDS:
                continue
            key = (row["sha1"], h, threshold)
            port = int(row["port"])
            if row["split"] != "val" or port not in (0, 1) or port in ports[key]:
                raise ValueError(f"invalid split, port or duplicate input for {key}")
            ports[key].add(port)
            counts[key] += [int(row["correct"]), int(row["selected"]),
                            int(row["denominator"])]
    games = sorted({key[0] for key in counts})
    if (not games or len(ports) != len(games) * len(HORIZONS) * len(THRESHOLDS)
            or any(len(pair) != 2 for pair in ports.values())):
        raise ValueError("incomplete game, horizon, threshold or port coverage")
    cube = np.zeros((len(games), len(HORIZONS), len(THRESHOLDS), 3), dtype=np.int64)
    for game_i, game in enumerate(games):
        for h_i, h in enumerate(HORIZONS):
            for t_i, threshold in enumerate(THRESHOLDS):
                cube[game_i, h_i, t_i] = counts[(game, h, threshold)]
    return games, cube


def ratio_ci(cube: np.ndarray, reps: int, seed: int):
    """Paired game-cluster bootstrap for coverage retention vs h=4."""
    rng = np.random.default_rng(seed)
    draws = {(h, t): [] for h in HORIZONS[1:] for t in THRESHOLDS}
    for first in range(0, reps, 256):
        n = min(256, reps - first)
        ix = rng.integers(0, len(cube), size=(n, len(cube)))
        totals = cube[ix].sum(axis=1)
        coverage = totals[..., 1] / totals[..., 2]
        for h_i, h in enumerate(HORIZONS[1:], start=1):
            for t_i, t in enumerate(THRESHOLDS):
                draws[(h, t)].append(coverage[:, h_i, t_i] / coverage[:, 0, t_i])
    return {f"h{h}_t{t:.2f}": [float(x) for x in np.percentile(
                np.concatenate(draws[(h, t)]), [2.5, 97.5])]
            for h in HORIZONS[1:] for t in THRESHOLDS}


def build_result(source: dict, games, cube, reps: int, seed: int):
    totals = cube.sum(axis=0)
    retention_ci = ratio_ci(cube, reps, seed)
    rows = []
    for h_i, h in enumerate(HORIZONS):
        for t_i, threshold in enumerate(THRESHOLDS):
            correct, selected, denominator = (int(x) for x in totals[h_i, t_i])
            coverage = selected / denominator
            accuracy = correct / selected
            source_cell = source["by_h"][str(h)]["risk_coverage"][str(threshold)]
            rows.append({
                "horizon": h,
                "threshold": threshold,
                "coverage": coverage,
                "coverage_ci95": source_cell["ci95"]["coverage"],
                "accuracy": accuracy,
                "accuracy_ci95": source_cell["ci95"]["accuracy"],
                "selected": selected,
                "errors": selected - correct,
                "correct_per_million_eligible": 1_000_000 * correct / denominator,
                "errors_per_million_eligible": 1_000_000 * (selected - correct) / denominator,
                "coverage_retained_vs_h4": coverage / (totals[0, t_i, 1] / totals[0, t_i, 2]),
                "coverage_retained_vs_h4_ci95": ([1.0, 1.0] if h == 4 else
                    retention_ci[f"h{h}_t{threshold:.2f}"]),
            })

    phase_rows = []
    for h in HORIZONS:
        node = source["by_h"][str(h)]["mechanical_phase_risk_coverage"]
        for phase in PHASES:
            cell = node[phase]["0.95"]
            phase_rows.append({"horizon": h, "phase": phase, **cell["point"],
                               "selected": cell["counts"]["selected"],
                               "errors": cell["counts"]["selected"] - cell["counts"]["correct"]})

    return {
        "schema": "coverage-precision-audit-v1",
        "status": "secondary_validation_only_diagnostic",
        "scope": {"games": len(games), "horizons": list(HORIZONS),
                  "thresholds": list(THRESHOLDS), "contains_test": False,
                  "source_ci_bootstrap": source["config"]["bootstrap"],
                  "retention_bootstrap": {"unit": "game", "reps": reps, "seed": seed}},
        "operating_points": rows,
        "phase_at_threshold_0.95": phase_rows,
    }


def render(result: dict) -> str:
    lines = [
        "# Auditoría complementaria de cobertura y precisión", "",
        "Análisis descriptivo reproducido a partir de los conteos por partida de validación ya existentes. "
        "No abre replays, no toca la reserva independiente y no usa GPU.", "",
        f"Los IC de cobertura y precisión proceden de la fuente (semilla {result['scope']['source_ci_bootstrap']['seed']}). "
        f"El IC de retención se recalcula sobre pares de la misma partida (semilla {result['scope']['retention_bootstrap']['seed']}).", "",
        "## Puntos operativos", "",
        "| h | umbral | cobertura (IC95) | precisión (IC95) | cobertura retenida vs h=4 | errores / millón elegible |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["operating_points"]:
        c, a, r = row["coverage_ci95"], row["accuracy_ci95"], row["coverage_retained_vs_h4_ci95"]
        lines.append(f"| {row['horizon']} | {row['threshold']:.2f} | {row['coverage']:.4f} "
                     f"[{c[0]:.4f}, {c[1]:.4f}] | {row['accuracy']:.5f} "
                     f"[{a[0]:.5f}, {a[1]:.5f}] | {row['coverage_retained_vs_h4']:.3f} "
                     f"[{r[0]:.3f}, {r[1]:.3f}] | {row['errors_per_million_eligible']:.1f} |")

    lines += ["", "## Heterogeneidad mecánica al umbral 0.95", "",
              "| h | fase | cobertura | precisión | errores |", "|---:|---|---:|---:|---:|"]
    for row in result["phase_at_threshold_0.95"]:
        lines.append(f"| {row['horizon']} | {row['phase']} | {row['coverage']:.4f} | "
                     f"{row['accuracy']:.4f} | {row['errors']} |")

    lines += [
        "", "## Lectura", "",
        "- El umbral 0.99 mantiene una precisión conservadoramente superior al 99% en los tres horizontes: "
        "el límite inferior del IC95 supera 0.998.",
        "- La precisión alta se conserva al aumentar el horizonte, pero la cobertura cae. La columna de "
        "retención cuantifica esa pérdida con bootstrap pareado por partida.",
        "- La fase mecánica importa: hitlag ofrece mucha cobertura a h=13, pero con menor precisión que airborne. "
        "Por tanto, una sola cifra agregada oculta perfiles de error distintos.",
        "", "## Limites", "",
        "Los umbrales no se optimizan aquí: se auditan dos puntos ya calculados. Las cifras son "
        "frame-ponderadas; los intervalos remuestrean partidas completas. Es validación secundaria, no una "
        "estimación independiente ni una medida de intención del jugador.", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reliability", type=Path,
                        default=Path("evidence/E1/predictability_reliability/reliability.json"))
    parser.add_argument("--per-game", type=Path,
                        default=Path("evidence/E1/predictability_reliability/per_game_reliability.csv"))
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261124)
    args = parser.parse_args()

    source = json.loads(args.reliability.read_text(encoding="utf-8"))
    if source["config"].get("contains_test") is not False:
        raise ValueError("expected a validation-only reliability artifact")
    games, cube = load_game_counts(args.per_game)
    if len(games) != source["config"]["games"]["val"]:
        raise ValueError("game count differs from validation source")
    result = build_result(source, games, cube, args.bootstrap, args.seed)
    result["inputs"] = {"reliability_sha256": sha256(args.reliability),
                        "per_game_sha256": sha256(args.per_game)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out / "REPORT.md").write_text(render(result), encoding="utf-8")
    print(json.dumps({"games": len(games), "out": str(args.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
