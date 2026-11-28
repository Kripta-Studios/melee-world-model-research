"""Contraste pareado de dos brazos Yoshi/Fox con 48 semillas de la granja."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot" / "e3"))
from analysis import Group

CONTROL_POLICY = "faynt:10M-Arena,delay=1,own=1/YOSHI"
LINEAR_TREATMENT_POLICY = "faynt:10M-Arena,delay=1,own=1,present=learned/YOSHI"
FAYNT_REVISION = "96929127f522c3fe3fc4721bb6fd6f0236e06888"
FAYNT_MODEL_SHA256 = "d3a841e6f18eb86ed86d1e94ad0ffc8decebf8dfbb26cc5e670c0fd68a5409b2"
LINEAR_MODEL_SHA256 = "9ef01961d26030402de2ab28f6946bedae3867b872573d36ff55fb2bfb6e8f5b"


def read_arm(path, first, expected_policy, role):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    games = {row["seed"]: row for row in rows}
    if len(rows) != 48 or set(games) != set(range(first, first + 48)):
        raise ValueError(f"Semillas incompletas o repetidas: {path}")
    specs = {r["a"] for r in rows}
    if len(specs) != 1:
        raise ValueError(f"Hay más de una política en el brazo: {path}")
    policy = specs.pop()
    if policy != expected_policy:
        raise ValueError(
            f"El {role} no usa la política exacta preregistrada: "
            f"esperada {expected_policy!r}, observada {policy!r}"
        )
    for r in rows:
        if (r["b"] != "phillip:fox_d18_vs_yoshi_v3/FOX" or r["a_char"] != "YOSHI"
                or r["b_char"] != "FOX" or not r["sim"] or not r["ucf"]
                or r["score"] not in (0, 0.5, 1)):
            raise ValueError(f"Partida inesperada: {r}")
    return games, {"sha256": hashlib.sha256(raw).hexdigest(), "policy": policy,
                   "wins": sum(r["score"] == 1 for r in rows),
                   "ties": sum(r["score"] == 0.5 for r in rows),
                   "timeouts": sum(r["timeout"] for r in rows),
                   "margin": sum(r["stocks_a"] - r["stocks_b"] for r in rows) / len(rows)}


def read_treatment_provenance(path):
    metrics = json.loads(path.read_text())
    expected = {
        "schema": "faynt_present_metrics.v1",
        "mode": "learned",
        "horizon_frames": 1,
        "policy_mask": ["p1.x", "p1.y"],
    }
    for key, value in expected.items():
        if metrics.get(key) != value:
            raise ValueError(f"Proveniencia de tratamiento inesperada en {key}: {metrics.get(key)!r}")
    if metrics.get("model_sha256") != LINEAR_MODEL_SHA256:
        raise ValueError(
            "El SHA-256 del predictor no coincide con los pesos lineales congelados: "
            f"{metrics.get('model_sha256')!r}"
        )
    return {
        "expected_control_repo": "frisson-labs/Faynt-10M-Arena",
        "expected_control_revision": FAYNT_REVISION,
        "expected_control_model_sha256": FAYNT_MODEL_SHA256,
        "treatment_model": "research/fox_displacement/fox_dxdy_1f.npz",
        "measured_treatment_model_sha256": metrics["model_sha256"],
        "treatment_metrics_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "policy_mask": metrics["policy_mask"],
        "horizon_frames": metrics["horizon_frames"],
    }


def compare(control, treatment, first, treatment_metrics):
    ctrl, c_summary = read_arm(control, first, CONTROL_POLICY, "control")
    treat, t_summary = read_arm(treatment, first, LINEAR_TREATMENT_POLICY, "tratamiento")
    provenance = read_treatment_provenance(treatment_metrics)
    pairs = []
    blocks = Counter()
    for i in range(0, 48, 2):
        stage = ctrl[first + i]["stage"]
        blocks[stage] += 1
        for port in (1, 2):
            seed = first + i + port - 1
            a, b = ctrl[seed], treat[seed]
            if any((r["stage"], r["a_port"]) != (stage, port) for r in (a, b)):
                raise ValueError(f"No se conserva el par de puertos: {seed}")
            diff = (b["stocks_a"] - b["stocks_b"]) - (a["stocks_a"] - a["stocks_b"])
            pairs.append({"stage": stage, "pair_id": i // 2, "status": "ok", "delta": diff})
    if len(blocks) != 6 or set(blocks.values()) != {4}:
        raise ValueError(f"Diseño desequilibrado: {blocks}")
    group = Group(pairs, "delta", ["stage"], block_scope=())
    reps = group.replicates(10_000, np.random.default_rng(20261124))
    means = np.mean(list(reps.values()), axis=0)
    return {"seed_base": first, "n": len(pairs), "control": c_summary, "treatment": t_summary,
            "provenance": provenance,
            "paired_delta_stocks": float(np.mean(list(group.means().values()))),
            "bootstrap_ci95": np.quantile(means, [0.025, 0.975]).tolist(),
            "delta_by_stage": {s: d for (s,), d in sorted(group.means().items())},
            "worse_equal_better": [sum(int(np.sign(p["delta"])) == sign for p in pairs)
                                   for sign in (-1, 0, 1)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("treatment", type=Path)
    parser.add_argument("--treatment-metrics", type=Path, required=True)
    parser.add_argument("--first", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.control, args.treatment, args.first, args.treatment_metrics), indent=2))
