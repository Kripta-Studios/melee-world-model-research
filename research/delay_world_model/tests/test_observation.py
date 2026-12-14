"""Synthetic two-lane worker. No weights, simulation or campaign inputs."""
from collections import Counter
import gzip
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from dwm.data import simlog
from dwm.data.raw_control import PhysicalCodec
from dwm.farm import observation, physical_observer, reference, telemetry as metrics
from dwm.farm.telemetry import Telemetry
from dwm.farm.tracking import Trajectories
from dwm.registry.records import sha
from farm.common import Frame
from farm.faynt import NEUTRAL
from farm.present import CausalSeat, FrozenDecision, OracleBatch, notify


_SEEDS = (20008, 20009)
_LENGTHS = (8, 11)
_PLAYER = [("buttons", "<u2"), ("main_x", "i1"), ("main_y", "i1"), ("c_x", "i1"),
           ("c_y", "i1"), ("l", "u1"), ("r", "u1")]
_SLOT = [("source_player", "i4"), ("action_id", "i4"), ("on_ground", "i4"),
         ("stocks", "i4"), ("pos_x", "f4"), ("pos_y", "f4")]


def _state(t):
    a = np.zeros(2, dtype=[("frame_id", "i4"), ("stage_id", "i4"), ("slots", _SLOT, (2,))])
    a["frame_id"], a["stage_id"] = t - 123, 31
    a["slots"]["source_player"] = [0, 1]
    a["slots"]["action_id"] = 14
    a["slots"]["stocks"], a["slots"]["on_ground"] = 4, 1
    return a


def _choice(f, lane):
    pad = NEUTRAL.copy()
    pad[0], pad[5] = .25 + .5 * ((f+lane) % 2), int(f % 3 == 2)
    pad[6] = float(f >= 6)
    return pad


class _Arena:
    """Only substitute the model load and forward. Use the real observer clocks."""
    def __init__(self, seats, campaign_seed, game_seeds, delay, temperature):
        assert campaign_seed == 1 and game_seeds == _SEEDS and temperature == 1.
        self.seats, self.delay = seats, delay
        self.consumed = np.zeros(2, bool)
        self.queued = np.tile(NEUTRAL, (2, 1, 1))
        self.step = SimpleNamespace(logical_frame=np.full(2, -1), uniforms=None)

    def act(self, frame):
        f = int(frame.obs[0]["frame_id"]) + 123 - self.delay
        frame.obs["stage_id"] = -1  # The worker must have supplied a private copy.
        if f >= 0:
            for i, (lane, _) in enumerate(self.seats):
                self.consumed[i] = frame.active[lane]
                self.queued[i, 0] = _choice(f, lane)
                self.step.logical_frame[i] = f


def _brain(role, d, neutral2=False):
    return SimpleNamespace(
        delay=d, observation_delay=d, observers=(), consumed=np.zeros(2, bool), tape=True, pseed=1,
        step=SimpleNamespace(logical_frame=np.full(2, -1), temperature=1., uniforms=np.zeros((2, 2)),
                             tape=SimpleNamespace(role=role)),
        queued=np.tile(NEUTRAL, (2, d+1, 1)), neutral2=neutral2, gate_by_lane={0: Counter(), 1: Counter()},
        last_read=[None, None])


def _setup(isolated, monkeypatch, arm, *, logging=True, telemetry=True, technical=False, dense=True):
    present = arm in ("E-full", "E-matched")
    d = 0 if technical or arm == "E-full" else 6
    side = "a" if technical else "b"
    policy = ("present" if present else "faynt") + ":10M-Arena/FOX"
    remote = arm == "E-matched"
    rival = "scripted:neutral/FOX" if technical else ("phillip:plat/FOX" if remote else "faynt:10M-Base/FOX")
    cell = dict(exp_id="T-DET-02" if technical else "F0-smoke", seed0=_SEEDS[0], lanes=2, games=2,
                orientation="AB" if technical else "BA", design_D=6, delay_D=6 if present else d,
                campaign_seed=1, telemetry=telemetry, simlog=logging, arm=arm,
                a=policy if technical else rival, b=rival if technical else policy,
                rival_delay=21 if remote else 0, rival_sha="b"*64, module_sha={"consumer": "a"*64},
                sim_binary_sha="c"*64, code_rev="d"*64, sim_rev="e"*40, adapter_rev="e"*64,
                data_sha="f"*64, rng=dict(remote_batch_seed=_SEEDS[0], batch=2, remote_batch_order=[0, 1]))
    ctx = SimpleNamespace(cell=cell, technical=technical, cell_id=sha(cell), attempt_id=1,
                          out=None if technical else isolated["DWM_RUNS"] / "trial",
                          policy_side=side, rival_delay=cell["rival_delay"])
    ports = (1, 2) if technical else (2, 1)
    bot = _brain("policy", d, neutral2=arm == "N2")
    other = SimpleNamespace() if remote or technical else _brain("rival", 0)
    roles = dict(policy=([(1, ports[1]), (0, ports[0])], bot),
                 rival=([(0, 3-ports[0]), (1, 3-ports[1])], other))
    root = isolated["G"] / "dwm-simlog"
    monkeypatch.setenv("DWM_SIMLOG_DIR", str(root))
    (isolated["DWM_REG"] / "rivals.json").write_text(json.dumps(
        {"plat": dict(sha256=cell["rival_sha"], reserved=False, delay=21)}))
    monkeypatch.setattr(physical_observer, "_edges", lambda: {31: 68.})
    monkeypatch.setattr(reference, "_new_brain", _Arena)
    if dense:
        monkeypatch.setattr(observation, "Telemetry", lambda seed, games: Telemetry(seed, games, rate=1.))
    monkeypatch.setattr(simlog, "_frame", lambda state, applied: (
        int(state["frame_id"]), np.zeros((2, 33), np.float32), np.zeros((4, 7), np.float32)))
    configs = [dict(seed=s, stage=31) for s in _SEEDS]
    watch = observation.FarmObservers(ctx, roles, configs)
    if present:
        assert len(bot.observers) == int(telemetry) + int(logging)
        if logging:
            assert bot.simlog in bot.observers
    if logging and not remote:
        assert bot.simlog is other.simlog
    watch.reset(_state(0))
    return watch, ctx, roles, root


def _act(roles, t, active, present, raw):
    seats, bot = roles["policy"]
    valid, games, pads = [], [], []
    bot.decision = None
    for i, (lane, port) in enumerate(seats):
        f = t - bot.delay if present else t
        bot.consumed[i] = active[lane] and f >= 0
        if not bot.consumed[i]:
            continue
        bot.step.logical_frame[i] = f
        choice = _choice(f, lane)
        if f == 1 and lane == 1:
            choice[12] = 1.  # A single mismatch outside the stick dimensions.
        bot.queued[i, :-1] = bot.queued[i, 1:]
        bot.queued[i, -1] = choice
        if bot.neutral2:
            bot.gate_by_lane[lane]["greedy_low_confidence" if f == 1 else "same_proposal"] += 1
        player = SimpleNamespace(action=14, x=t, y=lane)
        bot.last_read[i] = SimpleNamespace(p0=player, p1=player)
        if present:
            valid.append(CausalSeat(lane, port, 1, f, t))
            games.append(bot.last_read[i])
            pads.append(choice)
        emitted = choice if present else bot.queued[i, 0]
        for key, value in PhysicalCodec(port).raw(emitted).items():
            raw["players"][lane, port-1][key] = value
    if valid:
        bot.decision = FrozenDecision(tuple(valid), tuple(games), np.stack(pads), np.zeros(len(valid), bool), .25)
        truth = OracleBatch([], games, np.empty((0,)), [])
        notify(bot.observers, bot.decision, truth)
    other = roles["rival"][1]
    if hasattr(other, "consumed"):
        other.consumed[:] = active


def _play(watch, ctx, roles, *, bad_hash=False):
    history = Trajectories(2, ctx, roles)
    present = ctx.cell[ctx.policy_side].startswith("present:")
    active = np.ones(2, bool)
    previous = np.zeros(2, dtype=[("players", _PLAYER, (2,))])
    rows = {}
    for t in range(max(_LENGTHS)):
        state = _state(t)
        frame = Frame(state, previous, np.full(2, t > 0), np.full(2, t == 0), active)
        raw = np.zeros_like(previous)
        _act(roles, t, active, present, raw)
        history.record(raw["players"], active)
        watch.pre_step(frame, roles, raw)
        assert np.all(state["stage_id"] == 31)
        done = np.asarray(_LENGTHS) == t+1
        previous = raw.copy()
        watch.post_step(_state(t+1), previous, done)
        for lane in np.flatnonzero(done).tolist():
            row = dict(history.final(lane, (0., 0.), 1.), seed=_SEEDS[lane])
            if lane == 0 and bad_hash:
                row["traj_hash"] = "0"*64
            watch.final(lane, row)
            rows[lane] = row
            active[lane] = False
    return rows, watch.close()


@pytest.mark.parametrize("arm", ("E-full", "E-matched", "N2"))
def test_observers_measure_only_emitted_commands_and_verify_simlog(isolated, monkeypatch, arm):
    watch, ctx, roles, root = _setup(isolated, monkeypatch, arm)
    rows, cost = _play(watch, ctx, roles)
    delay = 0 if arm == "E-full" else 6
    counts = tuple(n-delay for n in _LENGTHS)
    assert cost["reference"]["delay"] == delay
    assert cost["reference"]["model_rows"] == 2 * max(counts)
    assert cost["reference"]["reference_frames"] == sum(counts)
    assert cost["reference"]["padding_rows"] == max(counts) - min(counts)
    path = root / cost["simlog"]["manifest"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == cost["simlog"]["sha256"]
    manifest = simlog.verify(path.parent)
    assert cost["simlog"]["games"] == len(manifest["games"]) == 2
    for game in manifest["games"]:
        lane = game["lane"]
        row, t = rows[lane], rows[lane]["telemetry"]
        n = counts[lane]
        assert game["traj_hash"] == row["traj_hash"]
        assert game["frames"] == _LENGTHS[lane] + 1
        assert game["metadata"]["policy_port"] == 2-lane
        assert game["delay"][1-lane] == delay
        assert t["cmd_reference_frames"] == t["observed_frames"] == n
        assert t["cmd_agree_d0"] == (n-lane)/n
        assert t["stick_change_rate"] == 1.
        assert t["sd_count"] is None and t["unavailable"]["sd_count"] == "sim_missing_ko_attribution"
        assert t["recovery_frames"] == _LENGTHS[lane] and t["recoveries_ok"] == 0
        assert "recoveries_ok" not in t["unavailable"] and "policy" in t["rng_roles"]
        item = t["detail"]
        payload = (ctx.out / item["file"]).read_bytes()
        assert item["sha256"] == hashlib.sha256(payload).hexdigest()
        doc = json.loads(gzip.decompress(payload))
        assert doc["regenerable"] is item["regenerable"] is True
        assert doc["seed"] == _SEEDS[lane]
        assert [x["physical_frame"] for x in doc["frames"]] == list(range(delay, n+delay))
        assert [x["logical_frame"] for x in doc["frames"]] == list(range(n))
        assert [x["cmd_agree_d0"] for x in doc["frames"]] == [not (lane and f == 1) for f in range(n)]
        if arm == "N2":
            assert t["unemitted_decisions"] == delay
            assert t["gate_total"] == _LENGTHS[lane] and t["gate_greedy_low_confidence"] == 1
            assert t["wm_ms_p50"] is None and t["anim_acc_opp"] is None
            assert "wm_ms" not in doc["frames"][0]
        else:
            assert t["wm_ms_p50"] == .25 and t["anim_acc_opp"] == 1.
        if arm == "E-matched":
            assert game["metadata"]["remote_rng"] == dict(seed=_SEEDS[0], batch_size=2, order=[0, 1])
            assert "rival" not in t["rng_roles"]
            archive = simlog.read_game(path.parent, lane=lane)
            assert not archive["available_mask"]["chosen13"][:, lane].any()
    with pytest.raises(ValueError, match="closure"):
        watch.close()


def test_simlog_offline_collection_rejects_mismatched_hash(isolated, monkeypatch):
    watch, ctx, roles, _ = _setup(isolated, monkeypatch, "E-matched", telemetry=False)
    with pytest.raises(ValueError, match="trajectories disagree"):
        _play(watch, ctx, roles, bad_hash=True)
    assert not ctx.out.exists()


@pytest.mark.parametrize("telemetry", (True, False))
def test_technical_scripted_trial_never_writes(isolated, monkeypatch, telemetry):
    watch, ctx, roles, root = _setup(isolated, monkeypatch, "A0", logging=False,
                                     telemetry=telemetry, technical=True)
    rows, cost = _play(watch, ctx, roles)
    assert not root.exists() and not list(isolated["DWM_RUNS"].iterdir())
    assert cost["simlog"] is None and (cost["reference"] is not None) == telemetry
    for row in rows.values():
        assert set(row["telemetry"]["rng_roles"]) == {"policy"}
        assert "detail" not in row["telemetry"]
        assert ("cmd_agree_d0" in row["telemetry"]) == telemetry


def test_observers_reject_omitted_or_repeated_boundary(isolated, monkeypatch):
    watch, ctx, roles, _ = _setup(isolated, monkeypatch, "A0", logging=False, technical=True)
    with pytest.raises(ValueError, match="reset"):
        watch.reset(_state(0))
    with pytest.raises(ValueError, match="post_step"):
        watch.post_step(_state(1), np.empty(2), np.zeros(2, bool))
    with pytest.raises(ValueError, match="finalization"):
        watch.final(0, {})
    with pytest.raises(ValueError, match="terminal"):
        watch.close()


@pytest.mark.parametrize("first_sampled", (True, False))
def test_observers_only_load_and_step_for_active_sample(isolated, monkeypatch, first_sampled):
    def draw(campaign, seed, f, role, head, index):
        assert (campaign, f, role, head, index) == (1, 0, "telemetry", "tele", 0)
        return 0. if first_sampled and seed == _SEEDS[0] else 1/8

    monkeypatch.setattr(metrics, "tape_uniform", draw)
    watch, ctx, roles, _ = _setup(isolated, monkeypatch, "N2", logging=False, dense=False)
    rows, cost = _play(watch, ctx, roles)
    report = cost["reference"]
    assert report["model_loaded"] is first_sampled
    expected = _LENGTHS[0]-6 if first_sampled else 0
    assert report["reference_frames"] == report["model_steps"] == expected
    assert report["model_rows"] == 2*expected and report["padding_rows"] == expected
    assert rows[0]["telemetry"]["sampled"] is first_sampled
    missing = rows[1]["telemetry"]
    assert not missing["sampled"] and missing["cmd_agree_d0"] is None
    assert missing["cmd_reference_frames"] == 0 and missing["observed_frames"] == _LENGTHS[1]-6
    assert missing["telemetry_rate"] == 1/8 and "detail" not in missing
