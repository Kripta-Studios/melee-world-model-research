"""Resume las tres celdas de cordura de 12_sanity.sh, emparejadas por semilla."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def read_cell(root, delay, own=False):
    directory = f"expl_y_d{delay}_own1" if own else f"sanity_y_d{delay}"
    path = root / directory / "results.jsonl"
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    games = {row["seed"]: row for row in rows}
    if len(rows) != 48 or set(games) != set(range(10000, 10048)):
        raise ValueError(f"Celda incompleta o con duplicados en {path}")
    for row in rows:
        option = ",own=1" if own else ""
        if (row["a"] != f"faynt:10M-Arena,delay={delay}{option}/YOSHI"
                or row["b"] != "phillip:fox_d18_vs_yoshi_v3/FOX"
                or not row["sim"] or not row["ucf"]):
            raise ValueError(f"Configuración inesperada en {path}")
    return games, hashlib.sha256(raw).hexdigest()


def margin(row):
    return row["stocks_a"] - row["stocks_b"]


def summarize(root, delays, own=False):
    results = {}
    for delay in delays:
        reference_delay = delay if own else 0
        reference, _ = read_cell(root, reference_delay)
        games, digest = read_cell(root, delay, own)
        differences = []
        for seed, game in games.items():
            base = reference[seed]
            if (game["stage"], game["a_port"]) != (base["stage"], base["a_port"]):
                raise ValueError(f"Escenario o puerto distinto para semilla {seed}")
            differences.append(margin(game) - margin(base))
        results[delay] = {
            "sha256": digest, "games": len(games),
            "scores": dict(sorted(Counter(row["score"] for row in games.values()).items())),
            "mean_stock_margin": mean(map(margin, games.values())),
            "reference_delay_without_own": reference_delay,
            "paired_stock_delta": mean(differences),
            "worse_equal_better": [sum(d < 0 for d in differences),
                                          differences.count(0), sum(d > 0 for d in differences)],
            "timeouts": sum(row["timeout"] for row in games.values()),
            "frames": sum(row["frames"] for row in games.values()),
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--delays", type=int, nargs="+", default=[0, 1, 10])
    parser.add_argument("--own", action="store_true", help="Compara own=1 con own=0 a igual demora")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.delays, args.own), indent=2))
