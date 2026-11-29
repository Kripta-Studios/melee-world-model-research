import importlib.util
from pathlib import Path


HERE = Path(__file__).parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_schedule_is_8_per_cell_with_unique_ports_and_interleaved_order():
    m = load("protocol")
    schedule = m.build_schedule()
    assert len(schedule) == 32
    assert {row["slippi_port"] for row in schedule} == set(range(52100, 52132))
    cells = {(row["stage"], row["candidate_port"]) for row in schedule}
    assert cells == {(s, p) for s in m.STAGES for p in (1, 2)}
    assert all(sum((r["stage"], r["candidate_port"]) == cell for r in schedule) == 8
               for cell in cells)
    assert all(len({(r["stage"], r["candidate_port"]) for r in schedule[i:i + 4]}) == 4
               for i in range(0, 32, 4))


def test_policy_specs_omit_seed_and_freeze_one_thread():
    m = load("run_game")
    specs = m.policy_specs(candidate_port=2, metrics=Path("/tmp/metrics.json"),
                           selector=Path("/tmp/selector.py"))
    assert "seed=" not in specs[1] and "seed=" not in specs[2]
    assert "threads=1" in specs[1] and "threads=1" in specs[2]
    assert "neutral2=1" in specs[2] and "neutral2=1" not in specs[1]


def test_duplicate_game_rng_is_reported_but_never_excluded():
    m = load("validate_campaign")
    duplicates = m.rng_duplicate_groups([
        {"id": "a", "game_random_seed_replay": 7},
        {"id": "b", "game_random_seed_replay": 8},
        {"id": "c", "game_random_seed_replay": 7},
    ])
    assert duplicates == [{"random_seed": 7, "game_ids": ["a", "c"], "count": 2}]


def test_replay_winner_uses_placement_and_timeout_tiebreak_uses_stocks_then_percent():
    m = load("validate_campaign")
    assert m.tiebreak_winner({1: 2, 2: 1}, {1: 99.0, 2: 0.0}) == 1
    assert m.tiebreak_winner({1: 2, 2: 2}, {1: 99.0, 2: 12.5}) == 2
    assert m.tiebreak_winner({1: 2, 2: 2}, {1: 12.5, 2: 12.5}) is None


def test_strength_gate_requires_lcb_margin_and_cell_floor():
    m = load("validate_campaign")
    assert m.strength_gate(0.61, 0.04, {"a": 3, "b": 4, "c": 5, "d": 6}) is True
    assert m.strength_gate(0.50, 1.0, {"a": 8, "b": 8, "c": 8, "d": 8}) is False
    assert m.strength_gate(0.61, -0.1, {"a": 8, "b": 8, "c": 8, "d": 8}) is False
    assert m.strength_gate(0.61, 0.1, {"a": 2, "b": 8, "c": 8, "d": 8}) is False


def test_attempt_acceptance_requires_clean_exit_result_metrics_and_one_replay(tmp_path):
    m = load("orchestrate")
    attempt = tmp_path / "attempt_1"
    (attempt / "replays").mkdir(parents=True)
    (attempt / "result.json").write_text("{}")
    (attempt / "candidate_metrics.json").write_text("{}")
    (attempt / "replays" / "game.slp").write_bytes(b"slp")
    assert m.attempt_acceptable(attempt, 0) is True
    assert m.attempt_acceptable(attempt, 124) is False
    (attempt / "replays" / "duplicate.slp").write_bytes(b"slp")
    assert m.attempt_acceptable(attempt, 0) is False


def test_child_env_prepends_isolated_runtime_to_pythonpath():
    m = load("orchestrate")
    env = m.child_env(Path("/private/runtime"), {"PYTHONPATH": "/shared"})
    assert env["PYTHONPATH"] == "/private/runtime:/shared"
    assert env["OMP_NUM_THREADS"] == "1"


def test_next_attempt_number_accounts_for_orphan_logs_and_directories(tmp_path):
    m = load("orchestrate")
    (tmp_path / "attempt_4.run.log").write_text("startup")
    (tmp_path / "attempt_2").mkdir()
    attempts = [{"attempt": 1}, {"attempt": 3}]
    assert m.next_attempt_number(tmp_path, attempts) == 5


def test_orphan_reconciliation_records_startup_without_scoring(tmp_path):
    m = load("reconcile_orphan_attempts")
    (tmp_path / "attempt_4" / "replays").mkdir(parents=True)
    (tmp_path / "attempt_4.run.log").write_text("No X11 display found\n")
    (tmp_path / "attempts.json").write_text('[{"attempt": 3}]')
    assert m.reconcile(tmp_path) == [4]
    rows = __import__("json").loads((tmp_path / "attempts.json").read_text())
    assert rows[-1]["classification"] == "startup_failure_no_replay"
    assert rows[-1]["accepted"] is False
    assert rows[-1]["observed"]["replay_count"] == 0
    assert m.reconcile(tmp_path) == []


def test_ingestion_companion_derives_explicit_scores_from_verified_winner():
    m = load("add_scores")
    payload = {"games": [
        {"id": "w", "candidate_port": 1, "winner_port": 1,
         "candidate_won": True, "winner_verified_from_replay_placement": True},
        {"id": "l", "candidate_port": 1, "winner_port": 2,
         "candidate_won": False, "winner_verified_from_replay_placement": True},
        {"id": "d", "candidate_port": 1, "winner_port": None,
         "candidate_won": False, "winner_verified_from_replay_placement": True},
    ]}
    assert [row["score"] for row in m.add_scores(payload)["games"]] == [1.0, 0.0, 0.5]


def test_scheduler_never_launches_two_games_on_same_core_set():
    m = load("orchestrate")
    pending = [{"core_set": "8-11"}]
    assert m.next_core_is_free(pending, {}) is True
    assert m.next_core_is_free(
        pending, {1: {"row": {"core_set": "8-11"}}}) is False
    assert m.next_core_is_free(
        pending, {1: {"row": {"core_set": "12-15"}}}) is True


def test_near_repeat_detection_uses_aligned_coarse_trajectory():
    m = load("validate_assigned_campaign")
    samples = {"a": [(1,), (2,), (3,)], "b": [(1,), (2,), (3,)],
               "c": [(9,), (9,), (9,)]}
    assert m.near_repeat_pairs(samples) == [
        {"game_ids": ["a", "b"], "aligned_coarse_similarity": 1.0}]

