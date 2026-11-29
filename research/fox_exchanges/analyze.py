"""Replay-unit exchange diagnostics for own Fox, neutral2 and human validation.

The definitions are frozen in protocol.json. This program reads published bot
archives plus an authorized validation manifest. It never reads a test split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pilot" / "e0"))
from parse_a6 import parse_game  # noqa: E402
from peppi_py._peppi import read_slippi  # noqa: E402

OWN_ARCHIVE = ROOT / "research/own_fox/game/replays/own_fox_scored_replays.zip"
OWN_MANIFEST = ROOT / "research/own_fox/game/replays/manifest.json"
OWN_253_ARCHIVE = ROOT / "research/own_fox/game/replays_step25300/own_fox_step25300_cpu9_replays.zip"
OWN_253_MANIFEST = ROOT / "research/own_fox/game/replays_step25300/manifest.json"
N2_DIR = ROOT / "research/fox_neutral2/replays"
N2_RATING_MANIFEST = ROOT / "research/fox_neutral2/rating_plan/faynt32_rating_manifest.json"
N2_CPU9_DIR = ROOT / "research/fox_neutral2/cpu9_control/replays"
VAL_MANIFEST = Path(r"D:\melee-data\own_fox\local_corpus_v1\val.jsonl")
EPS = 1e-4
ATTACK_MIN, ATTACK_MAX = 44, 69


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stage_name(stage: object) -> str:
    s = str(stage).upper().replace(" ", "_")
    if s in {"31", "BATTLEFIELD"} or "BATTLEFIELD" in s:
        return "BATTLEFIELD"
    if s in {"32", "FINAL_DESTINATION"} or "FINAL_DESTINATION" in s:
        return "FINAL_DESTINATION"
    return s


def bin_label(x: float, edges: tuple[float, ...]) -> str:
    lo = 0.0
    for hi in edges:
        if x < hi:
            return f"{lo:g}-{hi:g}"
        lo = hi
    return f"{lo:g}-inf"


def positive_starts(percent: np.ndarray, stocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    delta = np.diff(percent.astype(float), prepend=float(percent[0]))
    positive = (delta > EPS) & np.r_[False, stocks[1:] == stocks[:-1]]
    return delta, np.flatnonzero(positive & ~np.r_[False, positive[:-1]])


def event_clusters(arr: dict[str, np.ndarray]) -> list[dict]:
    events: list[dict] = []
    for victim in (0, 1):
        delta, starts = positive_starts(arr["percent"][:, victim], arr["stocks"][:, victim])
        positive = delta > EPS
        for at in starts:
            end = int(at)
            while end + 1 < len(delta) and positive[end + 1] and arr["stocks"][end + 1, victim] == arr["stocks"][at, victim]:
                end += 1
            events.append({"at": int(at), "end": end, "attacker": 1 - victim,
                           "victim": victim, "damage": float(delta[at:end + 1].sum())})
    return sorted(events, key=lambda e: (e["at"], e["victim"]))


def stratum(arr: dict[str, np.ndarray], at: int, focal: int, stage: str) -> str:
    dist = float(np.hypot(arr["pos_x"][at, 0] - arr["pos_x"][at, 1],
                          arr["pos_y"][at, 0] - arr["pos_y"][at, 1]))
    pct = max(0.0, float(arr["percent"][at, focal]))
    return f"{stage}|d={bin_label(dist, (15, 30, 50))}|p={bin_label(pct, (30, 60, 100))}"


def extract_openings(arr: dict[str, np.ndarray], stage: str, focal: int) -> list[dict]:
    events = event_clusters(arr)
    out: list[dict] = []
    previous_event_end = -10_000
    for i, ev in enumerate(events):
        prior_end = previous_event_end
        same_frame = [x for x in events if x["at"] == ev["at"]]
        if ev is not same_frame[0]:
            previous_event_end = max(previous_event_end, ev["end"])
            continue
        trade_opening = len({x["attacker"] for x in same_frame}) > 1
        transitions = np.flatnonzero(np.any(arr["stocks"][1:] != arr["stocks"][:-1], axis=1)) + 1
        latest_transition = int(transitions[transitions <= ev["at"]][-1]) if np.any(transitions <= ev["at"]) else 0
        stock_reset = latest_transition > prior_end
        reset = ev["at"] - prior_end >= 90 or stock_reset
        previous_event_end = max(previous_event_end, ev["end"])
        if not reset or trade_opening:
            continue
        opener = ev["attacker"]
        horizon = min(len(arr["frame_id"]) - 1, ev["at"] + 120)
        base_stocks = arr["stocks"][ev["at"]].copy()
        damage = ev["damage"]
        continuation = False
        interrupted = False
        censored_by_trade = False
        last = ev["end"]
        for later in events[i + 1:]:
            if later["at"] > horizon:
                break
            if np.any(arr["stocks"][later["at"]] != base_stocks):
                break
            simultaneous = [x for x in events if x["at"] == later["at"]]
            if len({x["attacker"] for x in simultaneous}) > 1:
                censored_by_trade = True
                last = later["at"]
                break
            if later["attacker"] != opener:
                interrupted = True
                last = later["at"]
                break
            damage += later["damage"]
            continuation = True
            last = later["end"]
        anchor = latest_transition if stock_reset else (0 if prior_end < 0 else prior_end + 1)
        out.append({"kind": "opening", "stratum": stratum(arr, anchor, focal, stage),
                    "latency": int(ev["at"] - anchor), "focal_opened": int(opener == focal),
                    "conversion_damage": damage, "continuation": int(continuation),
                    "interrupted": None if censored_by_trade else int(interrupted),
                    "censored_by_trade": censored_by_trade,
                    "sequence_frames": int(last - ev["at"] + 1)})
    return out


def extract_misses(arr: dict[str, np.ndarray], stage: str, focal: int) -> list[dict]:
    action = arr["action"][:, focal]
    attack = (action >= ATTACK_MIN) & (action <= ATTACK_MAX) & (arr["stocks"][:, focal] > 0)
    starts = np.flatnonzero(attack & ~np.r_[False, attack[:-1]])
    opp = 1 - focal
    opp_delta, _ = positive_starts(arr["percent"][:, opp], arr["stocks"][:, opp])
    focal_delta, _ = positive_starts(arr["percent"][:, focal], arr["stocks"][:, focal])
    out: list[dict] = []
    for start in starts:
        end = int(start)
        while end + 1 < len(attack) and attack[end + 1]:
            end += 1
        confirm_end = min(len(attack) - 1, end + 10)
        if np.any(opp_delta[start:confirm_end + 1] > EPS):
            continue
        base_stock = arr["stocks"][end, focal]
        punish_end = min(len(attack) - 1, end + 60)
        punished = False
        punish_latency = None
        for at in range(end + 1, punish_end + 1):
            if arr["stocks"][at, focal] != base_stock:
                break
            if focal_delta[at] > EPS:
                punished, punish_latency = True, at - end
                break
        out.append({"kind": "miss", "stratum": stratum(arr, end, focal, stage),
                    "punished": int(punished), "punish_latency": punish_latency,
                    "action_state": int(action[start])})
    return out


def replay_record(arr: dict[str, np.ndarray], meta: dict, replay_id: str, cohort: str,
                  focal_ports: list[int], source_sha256: str, attrs: dict) -> dict:
    stage = stage_name(meta["stage"])
    per = []
    for focal in focal_ports:
        per.append({"focal": focal, "openings": extract_openings(arr, stage, focal),
                    "misses": extract_misses(arr, stage, focal)})
    return {"replay_id": replay_id, "cohort": cohort, "stage": stage,
            "source_sha256": source_sha256, "frames": len(arr["frame_id"]),
            "perspectives": per, **attrs}


def load_archive(archive: Path, specs: list[dict], cohort: str, tmp: Path) -> list[dict]:
    rows = []
    with zipfile.ZipFile(archive) as zf:
        for spec in specs:
            path = Path(zf.extract(spec["member"], tmp / archive.stem))
            if digest(path) != spec["sha256"]:
                raise ValueError(f"hash mismatch: {spec['member']}")
            arr, meta = parse_game(str(path))
            col = list(meta["ports"]).index(spec["candidate_port"] - 1)
            attrs = {k: v for k, v in spec.items() if k not in {"member", "sha256", "candidate_port"}}
            rows.append(replay_record(arr, meta, spec["id"], cohort, [col], spec["sha256"], attrs))
    return rows


def own_specs() -> list[tuple[Path, list[dict]]]:
    out = []
    for archive, manifest_path, prefix in [(OWN_ARCHIVE, OWN_MANIFEST, ""),
                                            (OWN_253_ARCHIVE, OWN_253_MANIFEST, "step25300:")]:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        specs = []
        for g in manifest["games"]:
            checkpoint = g["id"].split(":", 1)[0] if ":" in g["id"] else "step25300"
            specs.append({"member": g["member"], "sha256": g["sha256"],
                          "candidate_port": g["candidate_port"], "id": prefix + g["id"],
                          "opponent": g["opponent"], "checkpoint": checkpoint})
        out.append((archive, specs))
    return out


def neutral2_specs() -> list[tuple[Path, list[dict]]]:
    manifest = json.loads((N2_DIR / "manifest.json").read_text(encoding="utf-8"))
    rating = json.loads(N2_RATING_MANIFEST.read_text(encoding="utf-8"))
    trajectory_by_id = {g["id"]: g["trajectory_sha256"] for g in rating["games"]}
    out = []
    for archive in manifest["archives"]:
        opponent = "Arena" if "faynt" in archive["file"] else "GM"
        specs = []
        for m in archive["members"]:
            game = m["game"]
            port = 1 if game.endswith("p1") else 2 if game.endswith("p2") else None
            if port is None:
                raise ValueError(f"candidate port unavailable: {game}")
            specs.append({"member": m["path"], "sha256": m["sha256"], "candidate_port": port,
                          "id": f"neutral2:{game}", "opponent": opponent, "checkpoint": "neutral2",
                          "trajectory_id": trajectory_by_id.get(game, f"unclustered:{m['sha256']}")})
        out.append((N2_DIR / archive["file"], specs))
    return out


def neutral2_cpu9_specs() -> tuple[Path, list[dict]]:
    manifest = json.loads((N2_CPU9_DIR / "manifest.json").read_text(encoding="utf-8"))
    specs = [{"member": g["replay"]["member"], "sha256": g["replay"]["sha256"],
              "candidate_port": g["candidate_port"], "id": f"neutral2_cpu9:{g['id']}",
              "opponent": "CPU9", "checkpoint": "neutral2", "policy_seed": g["policy_seed"],
              "trajectory_id": f"cpu9:{g['replay']['sha256']}"} for g in manifest["games"]]
    return N2_CPU9_DIR / manifest["archive"]["file"], specs


def select_human(tmp: Path) -> tuple[list[dict], dict]:
    manifest_rows = [json.loads(x) for x in VAL_MANIFEST.read_text(encoding="utf-8").splitlines()]
    sha1s = [r["sha1"] for r in manifest_rows]
    if sha1s != sorted(sha1s) or len(sha1s) != len(set(sha1s)):
        raise ValueError("validation manifest is not strictly SHA-1 sorted and unique")
    chosen, counts, examined = [], Counter(), 0
    for source in manifest_rows:
        if counts["BATTLEFIELD"] >= 8 and counts["FINAL_DESTINATION"] >= 8:
            break
        if source.get("split") != "val" or "test" in source.get("upstream_filter", "").lower():
            raise ValueError("human input is not clean validation")
        path = Path(source["raw_path"])
        if not path.exists():
            path = Path(r"D:\melee-data\e1\slp") / f"{source['sha1']}.slp"
        if digest(path) != source["sha256"]:
            raise ValueError(f"human hash mismatch: {source['sha1']}")
        arr, meta = parse_game(str(path))
        start = read_slippi(str(path), False).start
        players = start.get("players", [])
        if len(players) != 2 or any(p.get("character") != 2 or str(p.get("type")).lower() != "human" for p in players):
            raise ValueError(f"validation replay is not two human Fox players: {source['sha1']}")
        examined += 1
        stage = stage_name(meta["stage"])
        if stage not in counts or counts[stage] < 8:
            if stage in {"BATTLEFIELD", "FINAL_DESTINATION"} and counts[stage] < 8:
                counts[stage] += 1
                chosen.append(replay_record(arr, meta, f"human-val:{source['sha1']}", "human_validation",
                                            [0, 1], source["sha256"],
                                            {"opponent": "human", "checkpoint": "human", "split": "val"}))
    if counts["BATTLEFIELD"] != 8 or counts["FINAL_DESTINATION"] != 8:
        raise ValueError(f"insufficient human stage quota: {counts}")
    return chosen, {"manifest_sha256": digest(VAL_MANIFEST), "examined_until_quota": examined,
                    "selection": "sorted manifest order; first 8 BF and first 8 FD; stage only",
                    "selected_sha256": [r["source_sha256"] for r in chosen]}


METRICS = {"first_damage_latency_frames": ("openings", "latency"),
           "focal_first_damage_share": ("openings", "focal_opened"),
           "conversion_damage": ("openings", "conversion_damage"),
           "continuation_rate": ("openings", "continuation"),
           "interruption_rate": ("openings", "interrupted"),
           "punishment_after_miss_rate": ("misses", "punished")}


def replay_values(rows: list[dict], family: str, field: str, strata: set[str] | None = None) -> list[dict]:
    vals = []
    for row in rows:
        perspective_means, events = [], 0
        for p in row["perspectives"]:
            evs = p[family]
            if strata is not None:
                evs = [e for e in evs if e["stratum"] in strata]
            xs = [float(e[field]) for e in evs if e[field] is not None]
            if xs:
                perspective_means.append(float(np.mean(xs)))
                events += len(xs)
        if perspective_means:
            vals.append({"replay_id": row["replay_id"], "value": float(np.mean(perspective_means)), "events": events})
    return vals


def summarize(values: list[dict], rng: np.random.Generator) -> dict:
    x = np.asarray([v["value"] for v in values], dtype=float)
    if not len(x):
        return {"replays": 0, "events": 0, "mean": None, "ci95": [None, None]}
    boots = np.mean(rng.choice(x, size=(2000, len(x)), replace=True), axis=1)
    return {"replays": len(x), "events": sum(v["events"] for v in values),
            "mean": round(float(x.mean()), 6), "sd_across_replays": round(float(x.std(ddof=1)), 6) if len(x) > 1 else None,
            "ci95": [round(float(np.quantile(boots, .025)), 6), round(float(np.quantile(boots, .975)), 6)]}


def group_rows(rows: list[dict]) -> dict[str, list[dict]]:
    groups = {"own_all": [r for r in rows if r["cohort"] == "own"],
              "own_cpu9": [r for r in rows if r["cohort"] == "own" and r["opponent"] == "cpu:9"],
              "own_arena": [r for r in rows if r["cohort"] == "own" and "Arena" in r["opponent"]],
              "neutral2_arena": [r for r in rows if r["cohort"] == "neutral2" and r["opponent"] == "Arena"],
              "neutral2_gm": [r for r in rows if r["cohort"] == "neutral2" and r["opponent"] == "GM"],
              "neutral2_cpu9": [r for r in rows if r["cohort"] == "neutral2_cpu9"],
              "human_validation": [r for r in rows if r["cohort"] == "human_validation"]}
    for step in ("step1000", "step5300", "step25300"):
        groups[f"own_{step}"] = [r for r in rows if r["cohort"] == "own" and r["checkpoint"] == step]
    arena = groups["neutral2_arena"]
    groups["neutral2_arena_unique_trajectory"] = list({r["trajectory_id"]: r for r in reversed(arena)}.values())
    return groups


def strata_for(rows: list[dict], family: str) -> Counter:
    return Counter(e["stratum"] for r in rows for p in r["perspectives"] for e in p[family])


def values_by_replay_stratum(rows: list[dict], family: str, field: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        bucket: dict[str, list[float]] = defaultdict(list)
        for perspective in row["perspectives"]:
            for event in perspective[family]:
                if event[field] is not None:
                    bucket[event["stratum"]].append(float(event[field]))
        for s, values in bucket.items():
            out[s].append({"replay_id": row["replay_id"], "mean": float(np.mean(values)), "events": len(values)})
    return out


def standardized_pair(own: list[dict], comparator: list[dict], family: str, field: str) -> dict:
    """Standardize both cohorts to identical fixed weights over common strata.

    Within each stratum events are first averaged inside replay; replay means are
    then averaged equally. The common stratum weight is proportional to the
    smaller replay count from the two cohorts. This is descriptive, not causal.
    """
    a, b = values_by_replay_stratum(own, family, field), values_by_replay_stratum(comparator, family, field)
    shared = sorted(set(a) & set(b))
    raw_weights = {s: min(len(a[s]), len(b[s])) for s in shared}
    total = sum(raw_weights.values())
    weights = {s: raw_weights[s] / total for s in shared} if total else {}
    strata = {}
    for s in shared:
        strata[s] = {
            "weight": round(weights[s], 8),
            "own": {"replays": len(a[s]), "events": sum(x["events"] for x in a[s]),
                    "mean_of_replay_means": round(float(np.mean([x["mean"] for x in a[s]])), 6)},
            "comparator": {"replays": len(b[s]), "events": sum(x["events"] for x in b[s]),
                           "mean_of_replay_means": round(float(np.mean([x["mean"] for x in b[s]])), 6)},
        }
    def estimate(side: str) -> float | None:
        if not weights:
            return None
        return round(sum(weights[s] * strata[s][side]["mean_of_replay_means"] for s in shared), 6)
    return {"estimator": "within-stratum replay mean, then identical weights proportional to min cohort replay support",
            "interpretation": "descriptive standardization on observed common support; not matching or causal",
            "shared_strata": len(shared), "common_weight_denominator": total,
            "own_replays_any_supported_stratum": len({x["replay_id"] for s in shared for x in a[s]}),
            "comparator_replays_any_supported_stratum": len({x["replay_id"] for s in shared for x in b[s]}),
            "own_standardized": estimate("own"), "comparator_standardized": estimate("comparator"),
            "strata": strata}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("result.json"))
    args = ap.parse_args()
    protocol_path = Path(__file__).with_name("protocol.json")
    amendment_path = Path(__file__).with_name("protocol_amendment_1.json")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    amendment = json.loads(amendment_path.read_text(encoding="utf-8"))
    if amendment["status"] != "post-hoc-to-invalid-run; frozen-before-clean-rerun":
        raise ValueError("clean-rerun amendment not frozen")
    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="fox-exchanges-") as td:
        tmp = Path(td)
        for archive, specs in own_specs():
            rows += load_archive(archive, specs, "own", tmp)
        for archive, specs in neutral2_specs():
            rows += load_archive(archive, specs, "neutral2", tmp)
        cpu9_archive, cpu9_specs = neutral2_cpu9_specs()
        rows += load_archive(cpu9_archive, cpu9_specs, "neutral2_cpu9", tmp)
        human, human_audit = select_human(tmp)
        rows += human
    groups = group_rows(rows)
    rng = np.random.default_rng(20261129)
    summaries = {}
    for name, cohort in groups.items():
        summaries[name] = {metric: summarize(replay_values(cohort, family, field), rng)
                           for metric, (family, field) in METRICS.items()}
    matching = {}
    comparisons = [("own_all_vs_human", "own_all", "human_validation"),
                   ("own_cpu9_vs_human", "own_cpu9", "human_validation"),
                   ("own_arena_vs_human", "own_arena", "human_validation"),
                   ("own_arena_vs_neutral2_arena", "own_arena", "neutral2_arena"),
                   ("own_arena_vs_neutral2_unique_trajectory", "own_arena", "neutral2_arena_unique_trajectory"),
                   ("own_cpu9_vs_neutral2_cpu9", "own_cpu9", "neutral2_cpu9")]
    for comparison, own_group, comparator in comparisons:
        matching[comparison] = {"own_group": own_group, "comparator_group": comparator}
        for family in ("openings", "misses"):
            own_counts = strata_for(groups[own_group], family)
            comp_counts = strata_for(groups[comparator], family)
            shared = set(own_counts) & set(comp_counts)
            matching[comparison][family] = {
                "shared_strata": len(shared),
                "own_event_coverage": round(sum(own_counts[s] for s in shared) / max(1, sum(own_counts.values())), 6),
                "comparator_event_coverage": round(sum(comp_counts[s] for s in shared) / max(1, sum(comp_counts.values())), 6),
                "own_replay_coverage": round(len(replay_values(groups[own_group], family, list(METRICS.values())[0][1] if family == "openings" else "punished", shared)) / max(1, len(groups[own_group])), 6),
                "comparator_replay_coverage": round(len(replay_values(groups[comparator], family, "latency" if family == "openings" else "punished", shared)) / max(1, len(groups[comparator])), 6),
                "composition_counts": {s: {"own": own_counts[s], "comparator": comp_counts[s]} for s in sorted(shared)},
                "warning": "common-support restriction only; stratum distributions are not balanced",
                "summaries": {}
            }
            for metric, (metric_family, field) in METRICS.items():
                if metric_family == family:
                    matching[comparison][family]["summaries"][metric] = {
                        own_group: summarize(replay_values(groups[own_group], family, field, shared), rng),
                        comparator: summarize(replay_values(groups[comparator], family, field, shared), rng),
                        "standardized": standardized_pair(groups[own_group], groups[comparator], family, field)}
    trajectory_counts = Counter(r["source_sha256"] for r in groups["neutral2_arena"])
    n2_rating = json.loads(N2_RATING_MANIFEST.read_text(encoding="utf-8"))
    trajectory = n2_rating["trajectory"]
    published_trajectory_audit = {
        "scope": "29-game neutral2 N32 Arena block only; four earlier Arena games not included",
        "unique_exact_trajectories": trajectory["unique_exact_hashes"],
        "replays": len(n2_rating["games"]),
        "largest_exact_trajectory_multiplicity": max(g["count"] for g in trajectory["exact_duplicate_groups"]),
        "method": trajectory["method"]}
    result = {"schema": "fox-exchanges-result-v1", "analysis_status": "clean post-hoc observational rerun; not preregistered",
              "protocol_sha256": digest(protocol_path), "protocol_amendment_sha256": digest(amendment_path),
              "parser": "peppi-py + E0 rollback=LAST", "unit": protocol["unit"],
              "counts": {k: len(v) for k, v in groups.items()}, "human_selection_audit": human_audit,
              "neutral2_byte_duplicate_audit": {"unique_sha256": len(trajectory_counts), "replays": sum(trajectory_counts.values()),
                                                   "largest_identical_file_group": max(trajectory_counts.values())},
              "neutral2_published_n32_semantic_audit": published_trajectory_audit,
              "unmatched": summaries, "common_support_to_own": matching,
              "human_focal_share_note": "focal_first_damage_share is structurally 0.5 because both human perspectives are averaged; it is not a human benchmark",
              "replays": rows,
              "limitations": protocol["reporting"]["limitations"]}
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"out": str(args.out), "counts": result["counts"], "human": human_audit,
                      "neutral2_duplicates": result["neutral2_byte_duplicate_audit"]}, indent=2))


if __name__ == "__main__":
    main()
