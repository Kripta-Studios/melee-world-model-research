"""Reconstruct the public BT-MAP graph and evaluate explicitly hypothetical schedules.

Read-only planning tool: it never calls or writes to the public bench.
The public payload is reused from the repository's single distributed snapshot.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PUBLIC_SNAPSHOT_PATH = HERE.parent.parent / "landscape_2611" / "leaderboard_snapshot.json"
NEW = "hypothetical:neutral2"
ELO = 400 / np.log(10)
PRIOR_SD = 2.0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha256(value) -> str:
    blob=json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()
    return hashlib.sha256(blob).hexdigest()


def load_public_snapshot():
    return json.loads(PUBLIC_SNAPSHOT_PATH.read_text(encoding="utf-8"))["payload"]


def fit(games, players, iters=50):
    """Independent exact reimplementation of the pinned public Newton MAP fit."""
    idx = {p: i for i, p in enumerate(players)}
    a = np.array([idx[g[0]] for g in games], dtype=int)
    b = np.array([idx[g[1]] for g in games], dtype=int)
    s = np.array([g[2] for g in games], dtype=float)
    th = np.zeros(len(players))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(th[a] - th[b])))
        grad = -th / PRIOR_SD**2
        np.add.at(grad, a, s-p); np.add.at(grad, b, p-s)
        w = p*(1-p); H = -np.eye(len(players))/PRIOR_SD**2
        np.add.at(H, (a,a), -w); np.add.at(H, (b,b), -w)
        np.add.at(H, (a,b), w); np.add.at(H, (b,a), w)
        step = np.linalg.solve(H, grad); th -= step
        if np.abs(step).max() < 1e-9:
            break
    return th


def elo_ratings(games, players):
    names = sorted(set(players) | {p for g in games for p in g[:2]})
    th = fit(games, names)
    anchor = th[names.index("cpu:9")]
    return {p: float(1500 + ELO*(th[i]-anchor)) for i,p in enumerate(names)}


def graph_from_standings(snapshot: dict) -> tuple[list[tuple[str, str, float]], list[str]]:
    """Recover unordered game counts from the symmetric per-opponent records."""
    rows = snapshot["standings"]["board"]["players"]
    by_id = {r["id"]: r for r in rows}
    games: list[tuple[str, str, float]] = []
    for a in sorted(by_id):
        for b, rec in by_id[a]["opponents"].items():
            if a >= b:
                continue
            reverse = by_id[b]["opponents"][a]
            assert (rec["w"], rec["l"], rec["d"]) == (reverse["l"], reverse["w"], reverse["d"])
            games.extend([(a, b, 1.0)] * rec["w"])
            games.extend([(a, b, 0.0)] * rec["l"])
            games.extend([(a, b, 0.5)] * rec["d"])
    return games, sorted(by_id)


def ratings(base_games, players, additions=()):
    games = base_games + list(additions)
    return elo_ratings(games, players + [NEW])


def schedule_games(schedule: dict[str, tuple[int, int, int]]):
    out = []
    for opponent, (wins, losses, draws) in schedule.items():
        out += [(NEW, opponent, 1.0)] * wins
        out += [(NEW, opponent, 0.0)] * losses
        out += [(NEW, opponent, 0.5)] * draws
    return out


def evaluate(base_games, players, schedule):
    r = ratings(base_games, players, schedule_games(schedule))
    incumbent = r["faynt"]
    others = {k: v for k, v in r.items() if k != NEW}
    return {"schedule": {k: {"wins": x[0], "losses": x[1], "draws": x[2]} for k, x in schedule.items()},
            "games": sum(sum(x) for x in schedule.values()),
            "neutral2_elo": r[NEW], "refit_faynt_elo": incumbent,
            "refit_best_other_elo": max(others.values()),
            "above_baseline_3403": r[NEW] > 3403,
            "rank_1_after_refit": r[NEW] > max(others.values())}


def direct_frontier(base_games, players, max_games=160):
    """For each n, minimum wins in a direct series satisfying both target definitions."""
    rows = []
    for n in range(1, max_games + 1):
        lo, hi = 0, n
        found = None
        while lo <= hi:
            wins = (lo + hi) // 2
            e = evaluate(base_games, players, {"faynt": (wins, n-wins, 0)})
            if e["above_baseline_3403"] and e["rank_1_after_refit"]:
                found = (wins, e); hi = wins - 1
            else:
                lo = wins + 1
        if found:
            wins, e = found
            rows.append({"games": n, "wins": wins, "losses": n-wins,
                         "win_rate": wins/n, "neutral2_elo": e["neutral2_elo"],
                         "refit_faynt_elo": e["refit_faynt_elo"]})
    # keep only improvements in the required win fraction / useful reference sizes
    return rows


def expected_record(n: int, new_elo: float, opponent_elo: float):
    p = 1 / (1 + 10 ** ((opponent_elo-new_elo)/400))
    wins = round(n*p)
    return wins, n-wins, 0


def main():
    snapshot = load_public_snapshot()
    base_games, players = graph_from_standings(snapshot)
    board = {r["id"]: r for r in snapshot["standings"]["board"]["players"]}
    base = ratings(base_games, players)
    del base[NEW]
    errors = {p: base[p] - board[p]["elo"] for p in players}
    assert len(base_games) == snapshot["standings"]["games"]["rated"] == 4082
    assert max(abs(x) for x in errors.values()) < 0.51
    assert all(round(base[p]) == board[p]["elo"] for p in players)

    top = ["faynt", "phillip:gm", "reyn:stock_protection", "coach_jev",
           "coach:claude-haiku-4-5-20251001", "coach:gpt-6-luna",
           "coach:claude-sonnet-5-5", "hal:MASTER"]
    sweep_ladder = []
    for k in range(1, len(top) + 1):
        sweep_ladder.append(evaluate(base_games, players, {o: (8, 0, 0) for o in top[:k]}))

    frontier = direct_frontier(base_games, players)
    direct_selected = [x for x in frontier if x["games"] in (8, 9, 10, 11, 12, 16, 24, 32, 48, 64, 96, 128, 160)]

    # Fixed, scheduler-compatible 8-per-pair prospective block against six distinct opponents.
    prospective_opponents = ["faynt", "phillip:gm", "hal:MASTER", "reyn:stock_protection",
                             "coach_jev", "coach:claude-haiku-4-5-20251001"]
    prospective = {
        "perfect_sweep": evaluate(base_games, players, {o: (8, 0, 0) for o in prospective_opponents}),
        "expected_if_true_3403": evaluate(base_games, players,
            {o: expected_record(8, 3403, board[o]["elo"]) for o in prospective_opponents}),
        "expected_if_true_3500": evaluate(base_games, players,
            {o: expected_record(8, 3500, board[o]["elo"]) for o in prospective_opponents}),
    }

    # Larger diversified hypothetical blocks, rounded expected records for a true 3500 player.
    diversified = []
    for per_opponent in (8, 16, 24, 32, 48):
        sched = {o: expected_record(per_opponent, 3500, board[o]["elo"]) for o in top}
        diversified.append({"assumed_true_elo": 3500, "per_opponent": per_opponent,
                            **evaluate(base_games, players, sched)})

    result = {
        "scope": "READ-ONLY HYPOTHETICAL PLANNING; no games submitted and no leaderboard mutation",
        "pins": {"api_url": "https://melee.m19182.dev/api/bench",
                 "original_api_raw_sha256": "7ef47a46f83b35bd4a639265b31556fb064a06b4e34adae413e1f4332af44242",
                 "distributed_snapshot_path": "research/landscape_2611/leaderboard_snapshot.json",
                 "distributed_snapshot_sha256": sha256(PUBLIC_SNAPSHOT_PATH),
                 "canonical_payload_sha256": canonical_sha256(snapshot),
                 "standings_generated_unix": snapshot["standings"]["generated"],
                 "official_repo_main_revision": "b905644c2770c343d8b46801e06836c497eca3cd",
                 "official_ratings_url": "https://raw.githubusercontent.com/mateo19182/melee-llm/b905644c2770c343d8b46801e06836c497eca3cd/melee_llm/ratings.py",
                 "official_ratings_sha256": "1a1da0b6981c5c72ac9ed5e04f880d8760e0bbf835926e0e824fde84955061fb",
                 "official_bench_ratings_url": "https://raw.githubusercontent.com/mateo19182/melee-llm/b905644c2770c343d8b46801e06836c497eca3cd/melee_llm/bench/ratings.py",
                 "official_bench_ratings_sha256": "784a64b3ba15354727d0fca3fc4f74b61840d53acb10075f5140551ccef05d0a"},
        "official_method": snapshot["standings"]["method"],
        "reconstruction": {"rated_games": len(base_games), "players": len(players),
                           "rounded_classification_exact": all(round(base[p]) == board[p]["elo"] for p in players),
                           "max_abs_elo_error_before_rounding": max(abs(x) for x in errors.values()),
                           "mean_abs_elo_error_before_rounding": sum(abs(x) for x in errors.values())/len(errors),
                           "reconstructed_faynt_elo": base["faynt"],
                           "published_faynt_elo": board["faynt"]["elo"]},
        "baseline_top": [{"id": p, "elo": board[p]["elo"], "games": board[p]["games"],
                          "record": [board[p]["wins"], board[p]["losses"], board[p]["draws"]]} for p in top],
        "definitions": {"above_baseline": "hypothetical neutral2 MAP Elo > frozen public 3403",
                        "rank_1_after_refit": "hypothetical neutral2 MAP Elo > every incumbent after refitting the whole graph"},
        "direct_faynt_frontier_selected": direct_selected,
        "eight_game_sweeps_over_top_k": sweep_ladder,
        "prospective_48": prospective,
        "diversified_expected_true_3500": diversified,
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"reconstruction": result["reconstruction"],
                      "direct": direct_selected, "prospective_48": prospective,
                      "diversified": diversified}, indent=2))


if __name__ == "__main__":
    main()
