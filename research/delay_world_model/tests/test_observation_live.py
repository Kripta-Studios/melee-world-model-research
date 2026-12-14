"""Short closed-loop acceptance check of the two observer boundaries.

Runs live actors and MB in memory. Uses smoke seeds and writes only in
pytest's private directory, never in a supervisor attempt or an experiment.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


pytestmark = [pytest.mark.sim, pytest.mark.weights]
_SEEDS = (20014, 20015)  # 1/8 tape selects only the second seat at campaign seed 1.


def _trace(cell, configs, tmp_path, *, checkpoint=False):
    import melee_sim as msl
    from farm.common import Frame
    from farm.run import Player, RING, DATA, brain, seat_groups
    from farm.shadow import verify_exact
    from dwm.registry.records import sha
    from dwm.farm.observation import FarmObservers
    from dwm.farm.tracking import Trajectories

    ctx = SimpleNamespace(cell=cell, technical=False, cell_id=sha(cell), attempt_id=1,
                          out=tmp_path / sha(cell), policy_side="a", rival_delay=6)
    ctx.out.mkdir()
    a, b = [Player.parse(cell[k]) for k in ("a", "b")]
    seat_order, groups = seat_groups(a, b, 2, dwm=True)
    roles = {}
    seen = []
    results = {}
    from contextlib import ExitStack
    from farm.shadow import allocate_es, check_es_layout
    with ExitStack() as stack:
        try:
            for (kind, spec), seats in groups.items():
                role = "policy" if spec == a.spec else "rival"
                bot = brain(kind, spec, seats, _SEEDS[0], False, False, dwm=True, role=role,
                            campaign_seed=1, game_seeds=_SEEDS)
                roles[role] = (seats, bot)
            actor = roles["policy"][1]
            history = Trajectories(2, ctx, roles)
            owner = None
            if checkpoint:
                from farm.checkpoint_es import CheckpointES
                assert cell["arm"] == "Es"
                env = stack.enter_context(msl.EnvBatch(batch_size=2, length=RING, action_format="raw",
                                                      data_dir=str(DATA), ucf_cardinals_1_0_enabled=True))
                owner = stack.enter_context(CheckpointES(env, actor.observation_delay, True))
                actor.attach_shadow(2, DATA, True, sim=owner.delivery)
            elif cell["arm"] == "Es":
                primary, sim = allocate_es(2, actor.observation_delay, DATA, True, configs[0])
                env = stack.enter_context(primary)
                actor.attach_shadow(2, DATA, True, sim=sim)
            else:
                env = stack.enter_context(msl.EnvBatch(batch_size=2, length=RING, action_format="raw",
                                                       data_dir=str(DATA), ucf_cardinals_1_0_enabled=True))
            env.configure_matches(configs)
            env.reset_all()
            if cell["arm"] == "Es":
                simulator = owner if owner is not None else actor.shadow
                for lane, cfg in enumerate(configs):
                    simulator.configure(lane, cfg)
                simulator.reset([0, 1])
                if owner is None:
                    check_es_layout(env, actor.shadow)
            watch = FarmObservers(ctx, roles, configs)
            watch.reset(env.current_frame)
            active, fresh, valid = np.ones(2, bool), np.ones(2, bool), np.zeros(2, bool)
            inputs = np.zeros(2, env.raw_action_view.dtype)
            assert seat_order == [1, 2]
            while active.any():
                t = env.t
                assert t < 256
                if owner is not None:
                    owner.prepare(inputs, valid, fresh, active)
                frame = Frame(env.current_frame, inputs, valid, fresh, active)
                raw = env.raw_action_view[t]
                for seats, bot in roles.values():
                    for (lane, port), pad in zip(seats, bot.act(frame), strict=True):
                        if active[lane]:
                            raw[lane]["players"][port-1] = pad
                history.record(raw["players"], active)
                if owner is not None:
                    assert owner.ready.any() == (actor.decision is not None)
                    assert not owner.verify().any()
                elif cell["arm"] == "Es" and actor.decision is not None:
                    assert not verify_exact(actor.shadow, env, actor.shadow._last).any()
                before = raw.copy()
                watch.pre_step(frame, roles, raw)
                assert raw.tobytes() == before.tobytes()
                seen.append((frame.obs[active].tobytes(), raw[active].tobytes()))
                env.step(active.astype(np.uint8))
                np.copyto(inputs, raw, where=active)
                valid |= active
                fresh[:] = False
                done = active & env.terminal_view[t]["done"].astype(bool)
                watch.post_step(env.current_frame, inputs, done)
                for lane in np.flatnonzero(done).tolist():
                    row = dict(history.final(lane, [0., 0.], 0.), seed=_SEEDS[lane])
                    watch.final(lane, row)
                    results[lane] = row
                    active[lane] = False
            summary = watch.close()
            assert len(results) == 2 and results[0]["physical_frames"] < results[1]["physical_frames"]
            return seen, results, summary, ctx.out
        finally:
            for _, bot in roles.values():
                if hasattr(bot, "close"):
                    bot.close()


@pytest.mark.parametrize("arm,checkpoint", (("Es", False), ("N2", False), ("Es", True)))
def test_observers_real_actors_are_passive_through_last_frame(tmp_path, monkeypatch, arm, checkpoint):
    from dataclasses import replace
    import melee
    from melee_llm.sim.state import SIM_STAGE
    from dwm.farm import campaign, observation
    from dwm.data import simlog
    from dwm.registry.records import file_sha, sha
    from simlog_cases import _config

    # These are test observers built directly, outside launch.guard and without
    # a campaign. Restrict their temporary detail files to this one fixture.
    def test_path(path):
        path = Path(path)
        assert not path.is_symlink() and path.resolve() == path and tmp_path in path.parents
        return path

    monkeypatch.setattr(observation, "safe_run_path", test_path)
    root = tmp_path / "simlog"
    monkeypatch.setenv("DWM_SIMLOG_DIR", str(root))
    names = ("10M-Arena", "10M-Base")
    inv = campaign.Inventory()
    policy, rival = [inv.native(name)[1] for name in names]
    spec = "present:10M-Arena,arm=Es" if arm == "Es" else "neutral2:10M-Arena"
    c = dict(exp_id="F0-smoke", seed0=_SEEDS[0], lanes=2, games=2, design_D=6, delay_D=6,
             campaign_seed=1, arm=arm, a=spec+",delay=6,own=1,pseed=1,tape=1/FOX",
             b="faynt:10M-Base,delay=6,own=1,pseed=2,tape=1/FOX", orientation="AB",
             rival_delay=6, rival_sha=rival, module_sha={"consumer": policy}, **campaign.revisions())
    configs = [_config(_SEEDS[0]), replace(_config(_SEEDS[1]), max_frame=47,
                                           stage=SIM_STAGE[melee.Stage.FINAL_DESTINATION])]
    plain, rows, report, _ = _trace(dict(c, telemetry=False, simlog=False), configs, tmp_path,
                                     checkpoint=checkpoint)
    assert report == {"reference": None, "simlog": None} and not root.exists()
    watched, logged, report, out = _trace(dict(c, telemetry=True, simlog=True), configs, tmp_path,
                                         checkpoint=checkpoint)
    assert watched == plain
    assert report["reference"]["sampled_seats"] == 1
    assert report["reference"]["reference_frames"] == len(plain)-6
    folder = (root / report["simlog"]["manifest"]).parent
    assert sha(simlog.verify(folder)) == report["simlog"]["sha256"]
    for lane in (0, 1):
        left, right = rows[lane], logged[lane]
        for k in ("rng_sig", "traj_hash", "physical_frames", "logical_frames"):
            assert left[k] == right[k]
        assert left["telemetry"]["rng_roles"] == right["telemetry"]["rng_roles"]
        assert left["es_mismatch_frames"] == right["es_mismatch_frames"] == 0
        n = right["physical_frames"]
        game = simlog.read_game(folder, lane=lane)
        assert game["traj_hash"] == right["traj_hash"]
        assert len(game["done"]) == n+1 and game["done"][-1] and game["done"].sum() == 1
        assert game["metadata"]["policy_port"] == lane+1
        assert game["metadata"]["match_seed"] == _SEEDS[lane]
        info = right["telemetry"]
        assert info["sampled"] == bool(lane)
        assert info["observed_frames"] == n-6 and info["cmd_reference_frames"] == lane*(n-6)
        assert info["recovery_frames"] == n
        if arm == "N2":
            assert info["gate_total"] == n and info["unemitted_decisions"] == 6
        else:
            assert info["shadow_frames"] == n-6 and info["native_images"]["pairs"] == n-6
            if checkpoint:
                assert info["native_images"]["method"] == "checkpoint/full/v1"
                assert info["native_images"]["reference"] == info["native_images"]["projected"]
        if lane == 1:
            detail = out / info["detail"]["file"]
            assert file_sha(detail) == info["detail"]["sha256"]
            data = json.loads(gzip.decompress(detail.read_bytes()))
            assert data["regenerable"] and len(data["frames"]) == n-6
        else:
            assert "detail" not in info
    print("observer parity", arm, [(r["seed"], r["physical_frames"], r["traj_hash"])
                                  for r in logged.values()])
