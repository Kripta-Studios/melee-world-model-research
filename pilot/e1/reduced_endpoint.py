"""Sealed CPU endpoint for the reduced predictability study.

Consumes an explicit manifest of native E1 run directories. It never opens a
cache or a holdout: only config.json and validation metrics_per_game.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

HYPOTHESES = ("H_q", "H_w0", "H_w1")
ARCHITECTURES = ("prereg_base", "prereg16_items")
HORIZONS = {"H_q": (7, 13), "H_w0": (4, 8), "H_w1": (4, 8)}
ARMS = {"H_q": "q", "H_w0": "w0s", "H_w1": "w1l"}
Q_FIELDS = ("buttons", "stick", "cstick")


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_csv(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _game_map(config, expected_val_games):
    games = config.get("val_games")
    if not isinstance(games, list) or len(games) != expected_val_games or len(set(games)) != len(games):
        raise ValueError(f"val_games inválido: esperadas {expected_val_games}, recibidas {len(games or [])}")
    by_prefix = defaultdict(list)
    for game in games:
        by_prefix[str(game)[:10]].append(str(game))
    collisions = {p: gs for p, gs in by_prefix.items() if len(gs) != 1}
    if collisions:
        raise ValueError(f"gid de 10 caracteres ambiguo: {sorted(collisions)[:3]}")
    return {p: gs[0] for p, gs in by_prefix.items()}


def normalize_run(entry: dict, expected_val_games: int) -> list[dict]:
    """Native metrics_per_game.csv -> one primary scalar per game/horizon."""
    run = entry["run_dir"]
    config = load_json(os.path.join(run, "config.json"))
    if config.get("allow_test") or config.get("test_games") or config.get("split") == "test":
        raise ValueError(f"test access marker in {run}")
    hypothesis, architecture, seed = entry["hypothesis"], entry["architecture"], int(entry["seed"])
    if hypothesis not in HYPOTHESES or architecture not in ARCHITECTURES:
        raise ValueError(f"manifest entry invalid: {entry}")
    expected_kind = "prereg" if architecture == "prereg_base" else "prereg16"
    required = dict(label=entry["label"], arm=ARMS[hypothesis], seed=seed, enc_kind=expected_kind)
    bad = {k: (config.get(k), v) for k, v in required.items() if config.get(k) != v}
    if bad:
        raise ValueError(f"config/manifest mismatch in {run}: {bad}")
    if architecture == "prereg_base" and config.get("projectiles"):
        raise ValueError(f"base architecture reads projectiles: {run}")
    if architecture == "prereg16_items" and not config.get("projectiles"):
        raise ValueError(f"alternative architecture lacks projectiles: {run}")
    gid_map = _game_map(config, expected_val_games)
    native = _read_csv(os.path.join(run, "metrics_per_game.csv"))
    model = f"{entry['label']}@I_full" + ("" if hypothesis == "H_q" else "_oracle_u")
    out = []
    if hypothesis == "H_q":
        values = {}
        for row in native:
            if (row["model"] != model or row["family"] != "q" or row["field"] not in Q_FIELDS
                    or int(row["h"]) not in HORIZONS[hypothesis] or not row["subset"].startswith("all@")):
                continue
            gid = row["subset"].split("@", 1)[1]
            _validate_native_identity(row, gid, gid_map, seed)
            key = gid, int(row["h"]), row["field"]
            if key in values:
                raise ValueError(f"duplicate native metric: {key}")
            n = int(row["n"])
            if n <= 0 or not row.get("nll"):
                raise ValueError(f"q primary cell has no NLL/support: {key}")
            values[key] = n, float(row["nll"])
        for gid, game in sorted(gid_map.items()):
            for h in HORIZONS[hypothesis]:
                keys = [(gid, h, field) for field in Q_FIELDS]
                if not all(k in values for k in keys):
                    raise ValueError(f"missing q components: seed={seed} game={gid} h={h}")
                ns = {values[k][0] for k in keys}
                if len(ns) != 1:
                    raise ValueError(f"q component support mismatch: seed={seed} game={gid} h={h}")
                out.append(_cell(entry, game, h, next(iter(ns)), sum(values[k][1] for k in keys)))
    else:
        values = {}
        for row in native:
            if (row["model"] != model or row["family"] != "dyn" or row["field"] != "action"
                    or int(row["h"]) not in HORIZONS[hypothesis] or not row["subset"].startswith("event@")):
                continue
            gid = row["subset"].split("@", 1)[1]
            _validate_native_identity(row, gid, gid_map, seed)
            key = gid, int(row["h"])
            if key in values:
                raise ValueError(f"duplicate native metric: {key}")
            n = int(row["n"])
            if n > 0 and not row.get("acc"):
                raise ValueError(f"action event cell lacks accuracy: {key}")
            values[key] = n, None if n == 0 else 1.0 - float(row["acc"])
        for gid, game in sorted(gid_map.items()):
            for h in HORIZONS[hypothesis]:
                if (gid, h) not in values:
                    raise ValueError(f"missing action cell: seed={seed} game={gid} h={h}")
                n, value = values[gid, h]
                out.append(_cell(entry, game, h, n, value))
    return out


def _validate_native_identity(row, gid, gid_map, seed):
    if gid not in gid_map:
        raise ValueError(f"native primary row is not owned by a declared validation game: {gid}")
    if int(row["seed"]) != seed:
        raise ValueError(f"native metric seed mismatch: expected {seed}, got {row['seed']}")


def _cell(entry, game, horizon, n, value):
    return dict(schema="E1-reduced-endpoint-cell-v1", split="val", hypothesis=entry["hypothesis"],
                architecture=entry["architecture"], seed=int(entry["seed"]), game_sha1=game,
                horizon=int(horizon), n=int(n), value=value,
                metric={"H_q": "controller_total_nll", "H_w0": "one_minus_action_accuracy",
                        "H_w1": "one_minus_action_accuracy"}[entry["hypothesis"]])


def validate_manifest(manifest: dict, contract: dict) -> None:
    if manifest.get("schema") != "E1-reduced-endpoint-run-manifest-v1":
        raise ValueError("bad run manifest schema")
    seeds = list(map(int, contract["training"]["seeds"]))
    expected = {(h, a, s) for h in HYPOTHESES for a in ARCHITECTURES for s in seeds}
    got = {(r["hypothesis"], r["architecture"], int(r["seed"])) for r in manifest.get("runs", [])}
    if got != expected or len(manifest.get("runs", [])) != len(expected):
        raise ValueError(f"run manifest must contain exact 3x2x{len(seeds)} Cartesian product")


def pair_hypothesis(cells: list[dict], hypothesis: str, expected_seeds: list[int]) -> list[dict]:
    rows = [r for r in cells if r["hypothesis"] == hypothesis]
    values = {}
    for row in rows:
        key = row["architecture"], int(row["seed"]), row["game_sha1"], int(row["horizon"])
        if key in values:
            raise ValueError(f"duplicate normalized cell: {key}")
        values[key] = row
    games = sorted({r["game_sha1"] for r in rows})
    paired = []
    support_by_game_h = {}
    for game in games:
        present_seeds = []
        for seed in expected_seeds:
            deltas = []
            for h in HORIZONS[hypothesis]:
                kb, ka = ("prereg_base", seed, game, h), ("prereg16_items", seed, game, h)
                if kb not in values or ka not in values:
                    raise ValueError(f"missing paired cell: {hypothesis} seed={seed} game={game} h={h}")
                base, alt = values[kb], values[ka]
                if base["n"] != alt["n"]:
                    raise ValueError(
                        f"support-count mismatch: {hypothesis} seed={seed} game={game} h={h} "
                        f"base={base['n']} alt={alt['n']}"
                    )
                support_key = game, h
                if support_key in support_by_game_h and support_by_game_h[support_key] != base["n"]:
                    raise ValueError(
                        f"support-count mismatch across seeds: {hypothesis} game={game} h={h}"
                    )
                support_by_game_h[support_key] = base["n"]
                vb, va = base["n"] > 0, alt["n"] > 0
                if vb != va:
                    raise ValueError(f"valid-cell mismatch: {hypothesis} seed={seed} game={game} h={h}")
                if vb:
                    deltas.append(float(alt["value"]) - float(base["value"]))
            if deltas:
                paired.append(dict(hypothesis=hypothesis, seed=seed, game_sha1=game,
                                   n_horizons=len(deltas), delta=float(np.mean(deltas))))
                present_seeds.append(seed)
        if present_seeds and present_seeds != list(expected_seeds):
            raise ValueError(f"game does not carry every paired seed: {hypothesis} {game} {present_seeds}")
    if not paired:
        raise ValueError(f"no valid paired cells for {hypothesis}")
    return paired


def support_audit(cells: list[dict], hypothesis: str) -> dict:
    """Count paired valid and mutually-zero game/seed/horizon cells."""
    rows = [r for r in cells if r["hypothesis"] == hypothesis]
    seeds = sorted({int(r["seed"]) for r in rows})
    games = {r["game_sha1"] for r in rows}
    paired = pair_hypothesis(cells, hypothesis, seeds)
    total = len(games) * len(seeds) * len(HORIZONS[hypothesis])
    valid = sum(int(row["n_horizons"]) for row in paired)
    return {
        "paired_game_seed_horizon_cells": total,
        "valid_cells": valid,
        "both_zero_excluded_cells": total - valid,
    }


def _matrix(paired, expected_seeds):
    by_game = defaultdict(dict)
    for row in paired:
        by_game[row["game_sha1"]][int(row["seed"])] = float(row["delta"])
    games = sorted(by_game)
    for game in games:
        if sorted(by_game[game]) != list(expected_seeds):
            raise ValueError(f"incomplete seed cluster: {game}")
    return games, np.array([[by_game[g][s] for s in expected_seeds] for g in games], dtype=np.float64)


def _joint_bootstrap_draws(matrices, B, seed, hierarchical=False):
    """Bootstrap aligned game matrices with one shared game-index stream."""
    rng = np.random.default_rng(seed)
    ng = next(iter(matrices.values())).shape[0]
    if any(matrix.shape[0] != ng for matrix in matrices.values()):
        raise ValueError("joint bootstrap matrices are not aligned to one game universe")
    chunks = {name: [] for name in matrices}
    for start in range(0, B, 2_000):
        b = min(2_000, B - start)
        gi = rng.integers(0, ng, size=(b, ng))
        seed_indices = None
        if hierarchical:
            ns = next(iter(matrices.values())).shape[1]
            if any(matrix.shape[1] != ns for matrix in matrices.values()):
                raise ValueError("joint bootstrap seed dimensions differ")
            seed_indices = rng.integers(0, ns, size=(b, ns))
        for name, matrix in matrices.items():
            if hierarchical:
                sampled = matrix[gi[:, :, None], seed_indices[:, None, :]]
                counts = np.isfinite(sampled).sum(axis=(1, 2))
                sums = np.nansum(sampled, axis=(1, 2))
            else:
                game_values = np.full(ng, np.nan, dtype=np.float64)
                valid = np.isfinite(matrix).all(axis=1)
                game_values[valid] = matrix[valid].mean(axis=1)
                sampled = game_values[gi]
                counts = np.isfinite(sampled).sum(axis=1)
                sums = np.nansum(sampled, axis=1)
            if np.any(counts == 0):
                raise ValueError(f"bootstrap draw has no valid games for {name}")
            chunks[name].append(sums / counts)
    return {name: np.concatenate(parts) for name, parts in chunks.items()}


def _sign_permutation(game_delta, B, seed):
    rng = np.random.default_rng(seed)
    observed = abs(float(np.mean(game_delta)))
    extreme = 0
    for start in range(0, B, 5_000):
        b = min(5_000, B - start)
        signs = rng.integers(0, 2, size=(b, len(game_delta)), dtype=np.int8) * 2 - 1
        draws = np.mean(signs * game_delta, axis=1)
        extreme += int(np.count_nonzero(np.abs(draws) >= observed - 1e-15))
    return float((extreme + 1) / (B + 1))


def _holm(raw):
    m = len(raw); ordered = sorted(raw, key=raw.get); out = {}; running = 0.0
    for i, name in enumerate(ordered):
        running = max(running, (m - i) * raw[name])
        out[name] = min(1.0, running)
    return out


def infer_primaries(cells, expected_seeds, bootstrap=10_000, permutations=100_000, seed=20261121):
    results, raw_p, matrices = {}, {}, {}
    master_games = sorted({row["game_sha1"] for row in cells})
    master_index = {game: i for i, game in enumerate(master_games)}
    for hypothesis in HYPOTHESES:
        paired = pair_hypothesis(cells, hypothesis, expected_seeds)
        games, matrix = _matrix(paired, expected_seeds)
        aligned = np.full((len(master_games), len(expected_seeds)), np.nan, dtype=np.float64)
        aligned[[master_index[game] for game in games]] = matrix
        matrices[hypothesis] = aligned
        game_delta = matrix.mean(axis=1)
        results[hypothesis] = dict(delta=float(game_delta.mean()),
                                   sign_permutation_p=_sign_permutation(game_delta, permutations, seed),
                                   n_games=len(games), n_seeds=len(expected_seeds), lower_is_better=True,
                                   support=support_audit(cells, hypothesis))
        raw_p[hypothesis] = results[hypothesis]["sign_permutation_p"]
    cluster_draws = _joint_bootstrap_draws(matrices, bootstrap, seed, False)
    hierarchical_draws = _joint_bootstrap_draws(matrices, bootstrap, seed, True)
    for hypothesis in HYPOTHESES:
        results[hypothesis]["ci95"] = [float(x) for x in np.percentile(cluster_draws[hypothesis], [2.5, 97.5])]
        results[hypothesis]["hierarchical_seed_ci95"] = [
            float(x) for x in np.percentile(hierarchical_draws[hypothesis], [2.5, 97.5])]
    adjusted = _holm(raw_p)
    for hypothesis, result in results.items():
        result["holm_p"] = adjusted[hypothesis]
        result["superior"] = bool(result["delta"] < 0 and result["ci95"][1] < 0 and result["holm_p"] < .05)
        result["verdict"] = "superior" if result["superior"] else "inconclusive"
    return results


def validate_seal(seal_path, contract_path):
    seal = load_json(seal_path)
    if seal.get("schema") != "E1-reduced-predictability-seal-v1" or seal.get("status") != "SEALED":
        raise ValueError("reduced-study seal is absent/invalid")
    required = {"git_commit", "code_sha256", "sealed_utc", "authorized_by", "cpu_validation",
                "bindings", "files"}
    if not required <= set(seal):
        raise ValueError(f"reduced-study seal required fields missing: {sorted(required - set(seal))}")
    if (not re.fullmatch(r"[0-9a-f]{40}", str(seal["git_commit"]))
            or not re.fullmatch(r"[0-9a-f]{64}", str(seal["code_sha256"]))
            or not seal["sealed_utc"] or not seal["authorized_by"]
            or not isinstance(seal["cpu_validation"], dict)
            or seal["cpu_validation"].get("status") != "passed"):
        raise ValueError("reduced-study seal identity/authorization/CPU validation invalid")
    rel = "evidence/E1/reduced_predictability/contract.json"
    if not isinstance(seal["bindings"], dict) or seal["bindings"].get("contract") != rel:
        raise ValueError("seal contract binding is invalid")
    if seal.get("files", {}).get(rel) != sha256(contract_path):
        raise ValueError("contract hash does not match seal")
    return seal


def validate_analysis_settings(contract, synthetic, bootstrap, permutations):
    """Prevent a sealed endpoint from drifting from preregistered resampling."""
    expected_bootstrap = int(contract["inference"]["bootstrap"]["replicates"])
    expected_permutations = int(contract["inference"]["sign_permutation"]["replicates"])
    if not synthetic and (bootstrap != expected_bootstrap or permutations != expected_permutations):
        raise ValueError(
            "sealed analysis must use preregistered resampling counts: "
            f"bootstrap={expected_bootstrap}, permutations={expected_permutations}"
        )


def _write_csv(path, rows, fields=None):
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields or list(rows[0])); w.writeheader(); w.writerows(rows)


def _public_run_hashes(entries):
    out = []
    for entry in entries:
        run = entry["run_dir"]
        out.append(dict(hypothesis=entry["hypothesis"], architecture=entry["architecture"], seed=int(entry["seed"]),
                        run=os.path.basename(os.path.normpath(run)),
                        config_sha256=sha256(os.path.join(run, "config.json")),
                        metrics_per_game_sha256=sha256(os.path.join(run, "metrics_per_game.csv"))))
    return out


def aggregate(run_manifest_path, contract_path, out_dir, seal_path=None, synthetic=False,
              bootstrap=10_000, permutations=100_000):
    contract, manifest = load_json(contract_path), load_json(run_manifest_path)
    validate_manifest(manifest, contract)
    validate_analysis_settings(contract, synthetic, bootstrap, permutations)
    if not synthetic:
        if not seal_path:
            raise ValueError("--seal is required for a non-synthetic endpoint")
        validate_seal(seal_path, contract_path)
    expected_games = int(contract["data"]["val_games"])
    cells = []
    for entry in manifest["runs"]:
        cells += normalize_run(entry, expected_games)
    if any(row["split"] != "val" for row in cells):
        raise ValueError("endpoint accepts validation only; test/train forbidden")
    seeds = list(map(int, contract["training"]["seeds"]))
    primaries = infer_primaries(cells, seeds, bootstrap, permutations,
                                int(contract["inference"]["bootstrap"]["seed"]))
    paired = [row for h in HYPOTHESES for row in pair_hypothesis(cells, h, seeds)]
    game_rows = []
    for h in HYPOTHESES:
        games, matrix = _matrix([r for r in paired if r["hypothesis"] == h], seeds)
        game_rows += [dict(hypothesis=h, game_sha1=g, delta=float(d)) for g, d in zip(games, matrix.mean(1))]
    os.makedirs(out_dir, exist_ok=True)
    normalized_path = os.path.join(out_dir, "primary_cells.csv")
    paired_path = os.path.join(out_dir, "seed_game_deltas.csv")
    games_path = os.path.join(out_dir, "game_deltas.csv")
    _write_csv(normalized_path, cells)
    _write_csv(paired_path, paired)
    _write_csv(games_path, game_rows)
    summary = dict(schema="E1-reduced-endpoint-summary-v1", status="SYNTHETIC" if synthetic else "SEALED_ANALYSIS",
                   contrast="prereg16_items - prereg_base", lower_is_better=True,
                   inference=dict(bootstrap_replicates=bootstrap, sign_permutation_replicates=permutations,
                                  seed=int(contract["inference"]["bootstrap"]["seed"]),
                                  holm_family=list(HYPOTHESES),
                                  shared_game_indices_across=list(HYPOTHESES)),
                   primaries=primaries)
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False); fh.write("\n")
    report_path = os.path.join(out_dir, "REPORT.md")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(_report(summary))
    inputs = dict(contract_sha256=sha256(contract_path), run_manifest_sha256=sha256(run_manifest_path),
                  script_sha256=sha256(__file__), runs=_public_run_hashes(manifest["runs"]),
                  seal_sha256=sha256(seal_path) if seal_path else None)
    outputs = {os.path.basename(p): sha256(p)
               for p in (normalized_path, paired_path, games_path, summary_path, report_path)}
    artifact_manifest = dict(schema="E1-reduced-endpoint-artifacts-v1", inputs=inputs, outputs=outputs)
    with open(os.path.join(out_dir, "artifacts.json"), "w", encoding="utf-8") as fh:
        json.dump(artifact_manifest, fh, indent=2, ensure_ascii=False); fh.write("\n")
    return summary


def _report(summary):
    lines = ["# Endpoint del estudio reducido", "", f"Estado: **{summary['status']}**.", "",
             "| Hipótesis | Δ alternativa−base | IC95 juego | IC95 jerárquico | p signo | p Holm | Veredicto |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for h in HYPOTHESES:
        x = summary["primaries"][h]
        lines.append(f"| {h} | {x['delta']:+.6f} | [{x['ci95'][0]:+.6f}, {x['ci95'][1]:+.6f}] | "
                     f"[{x['hierarchical_seed_ci95'][0]:+.6f}, {x['hierarchical_seed_ci95'][1]:+.6f}] | "
                     f"{x['sign_permutation_p']:.6g} | {x['holm_p']:.6g} | {x['verdict']} |")
    lines += ["", "| Hipótesis | Celdas válidas | Excluidas n=0/n=0 | Total pareado |",
              "|---|---:|---:|---:|"]
    for h in HYPOTHESES:
        support = summary["primaries"][h]["support"]
        lines.append(f"| {h} | {support['valid_cells']} | {support['both_zero_excluded_cells']} | "
                     f"{support['paired_game_seed_horizon_cells']} |")
    lines += ["", "Negativo favorece `prereg16_items`. Las celdas sin eventos se excluyen por juego×horizonte "
              "solo cuando ambos brazos tienen soporte cero; cualquier desalineación aborta.", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-manifest", required=True)
    ap.add_argument("--contract", default="evidence/E1/reduced_predictability/contract.json")
    ap.add_argument("--seal")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bootstrap", type=int, default=10_000)
    ap.add_argument("--permutations", type=int, default=100_000)
    ap.add_argument("--allow-unsealed-synthetic", action="store_true")
    args = ap.parse_args(argv)
    result = aggregate(args.run_manifest, args.contract, args.out_dir, args.seal,
                       args.allow_unsealed_synthetic, args.bootstrap, args.permutations)
    print(json.dumps(result["primaries"], indent=2))


if __name__ == "__main__":
    main()
