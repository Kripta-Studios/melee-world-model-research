"""Write the immutable preregistration after checking local source hashes."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).parent
REPO = HERE.parents[2]
EXPECTED = {
    "protocol.py": "b2fe947ba5d904c8a4b5a1efddb6893a4662b9e9c62bce3f5a7268c2f2a70a43",
    "run_game.py": "eecb23116193014eb3e2f6e791d594a370b3034d0e4d503646d79ce4e7247f6b",
    "orchestrate.py": "4c96bcf77c8af23b8ad795c4f9ea48ce3f1e518736574f33ce9bb6c3ae444fef",
    "validate_campaign.py": "606d9e1b7411a28f0f0ad8702d901613f601125ebdfe5e5892eb7ef429bc7fbd",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    actual = {name: digest(HERE / name) for name in EXPECTED}
    if actual != EXPECTED:
        raise RuntimeError(f"source changed before freeze: {actual}")
    spec = importlib.util.spec_from_file_location("faynt32_protocol", HERE / "protocol.py")
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    payload = {
        "schema": "fox_neutral2_faynt32_dolphin_prereg.v1",
        "frozen_before_play": "2026-11-29T00:18:16+01:00",
        "purpose": "prospective local #1 confirmation against frozen Faynt Arena leader",
        "scope": "local approved assets only; no accounts, uploads, cloud or external data",
        "policies": {
            "candidate": "faynt:10M-Arena,neutral2=1,device=cpu,threads=1/FOX",
            "comparator": "faynt:10M-Arena,device=cpu,threads=1/FOX",
            "temperature": 1.0,
            "policy_seed": 0,
            "policy_seed_source": "implicit Faynt default; seed option omitted for both bots",
            "tuning_after_freeze": False,
        },
        "game_rules": {
            "stocks": 4, "timer_minutes": 8, "ucf": True,
            "mode": "fast", "stages": ["BATTLEFIELD", "FINAL_DESTINATION"],
        },
        "design": {
            "accepted_games": 32,
            "games_per_stage_candidate_port_cell": 8,
            "order": "eight four-cell rounds with a rotating within-round order",
            "early_stopping": False,
            "all_complete_games_included": True,
            "slippi_rng": "game-owned random_seed read from replay; duplicates retained and reported",
        },
        "resources": {
            "runtime": "/home/alvaro/melee-data/neutral2_faynt32_dolphin/runtime",
            "evidence": "/home/alvaro/melee-data/neutral2_faynt32_dolphin/campaign",
            "max_parallel_games": 2, "load_1m_serial_threshold": 12.0,
            "core_sets": ["8-11", "12-15"], "nice": 15,
            "threads_per_bot": 1, "gpu": False,
            "slippi_ports": "52100-52131",
        },
        "attempt_policy": {
            "official_process_limit_seconds": 1500,
            "term_then_kill_after_seconds": 30,
            "accepted": "exit 0, result, telemetry, exactly one replay, then full replay validation",
            "complete_game_retry": "never",
            "infrastructure_failure": "retain attempt and retry the same planned game once",
            "max_attempts_per_planned_game": 2,
            "duplicate_game_rng": "retain; never exclusion or retry trigger",
            "outcome_based_exclusion": "forbidden",
        },
        "validation": {
            "replay": "Game End GAME/TIME, no LRAS, stage/rules/UCF, exact PostFrame stocks and percent",
            "winner": "runner winner equals replay placement; stock/percent tiebreak checked",
            "time": "TIME ends at frame 28800; GAME no later than 28800",
        },
        "local_top1_gate": {
            "all_32_valid": True,
            "primary": "one-sided 95% Student-t lower bound of game score > 0.5",
            "secondary": "mean stock margin > 0 and at least 3 wins in every 8-game cell",
            "publication": "publish portable evidence to Kripta-Studios without PR only after full validation",
        },
        "schedule": protocol.build_schedule(),
        "frozen_hashes": {
            **actual,
            "melee_llm_revision": "ef8ff4ac180722a63bc623c90b3e0f57395bb0d6",
            "runtime_bots_init.py": "53c84d440a75a6a5be5d83fa8e73bc2c554929b92e3ee93e97c336fda8ad87c5",
            "runtime_bot_faynt.py": "f72d21319669f686ffc5085e50718126e077af546463d351c71297d2292b7a41",
            "installer": "3c38ceb4d2d22987ecc193d50a709a0543d1a491d3e097d7bac7eb59c2f1600b",
            "selector": "bbc6ce55d7c89f9f82d27a784c2f1e9a7df8a902b18a221e51b4cb6992118e89",
            "technical_parity": "08da2a292267c896e2753d6c5bb91bb575ba089bcc9ddc8baa5fbe9549524f49",
            "model.safetensors": "d3a841e6f18eb86ed86d1e94ad0ffc8decebf8dfbb26cc5e670c0fd68a5409b2",
            "iso": "0de05981a34156b9cedcef73c73d4244ac05cf6149ab3c9cfed917698819e464",
        },
    }
    target = HERE / "prereg.json"
    if target.exists():
        raise RuntimeError(f"refusing to overwrite frozen preregistration: {target}")
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(target)


if __name__ == "__main__":
    main()

