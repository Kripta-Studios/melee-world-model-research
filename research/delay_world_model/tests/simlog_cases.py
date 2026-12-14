"""Short technical matches for T-DATA-05/08. No policy weights or remote workers."""
from types import SimpleNamespace
import json

import numpy as np

from dwm.registry.records import sha, file_sha


DELAYS = (0, 1, 2, 4, 6, 12)
CHUNK = 23


def inventory(folder):
    """Local metadata only, including a reservation that cannot be found by name alone."""
    entries = {name: dict(sha256=sha(name), batched_sha256=sha(["batch", name]), delay=delay,
                          reserved=reserved) for name, delay, reserved in (
        ("plat", 21, False), ("held_fixture", 1, True),
        ("fox_d18_ditto_v4", 18, True), ("fox_d18_imitation_v3", 18, True))}
    (folder / "rivals.json").write_text(json.dumps(entries), encoding="utf-8")
    return entries


def _config(seed):
    import melee
    import melee_sim as msl
    from melee_llm.sim.state import SIM_STAGE

    return msl.MatchConfig(stage=SIM_STAGE[melee.Stage.BATTLEFIELD], seed=seed, max_frame=32,
                           ucf_cardinals_1_0_enabled=True,
                           players=tuple(msl.PlayerConfig(melee.Character.FOX.value, controller_port=i)
                                         for i in range(2)))


def _pad(f, port, seed):
    # Distinct carries across chunk boundaries, ports and resets. Include values
    # above the physical trigger cut-off of the predictor's 14-field codec.
    i = f + 11 * port + seed
    pad = np.zeros(13, np.float32)
    pad[:5] = ((i % 31)/30, (i % 9)/8, (i % 5)/4, (i % 3)/2, (i % 7)/6)
    pad[5+i % 8] = 1.
    return pad


def _play(env, log, cfg, generation, delays, remote):
    from dwm.data.history import projectiles
    from dwm.data.leak import e1_module
    from farm.faynt import NEUTRAL, FayntBrain, press
    from farm.present import FrozenDecision, CausalSeat
    from melee_llm.sim.controller import SimController
    from melee_llm.sim.state import StateBuilder
    import melee

    ad = e1_module("adapter_faynt")
    builder = StateBuilder(melee.Stage.BATTLEFIELD, [1, 2])
    controls = [SimController(1), SimController(2)]
    d, other = delays
    # The delayed action queue must actually clear stale nonneutral entries on reset.
    rival = SimpleNamespace(queued=np.ones((1, other+1, 13), np.float32))
    ids, rows, items, sent = [], [], [], []

    def observe(applied):
        state = env.current_frame[0]
        gs = builder.build(state, applied)
        ids.append(int(state["frame_id"]))
        rows.append(ad.gamestate_to_row(gs, (1, 2)).copy())
        items.append(projectiles(ad.gamestate_items(gs, (1, 2))))

    observe(None)
    for t in range(env.length):
        # Observation delay: F is first chosen at physical t=F+D.
        first = NEUTRAL
        if t >= d:
            first = _pad(t-d, 1, cfg.seed)
            seat = CausalSeat(0, 1, generation, t-d, t)
            choice = first[None].copy()
            frozen = FrozenDecision((seat,), (None,), choice, np.zeros(1, bool), 0.)
            log.observe(frozen, None)
            choice.fill(-1)  # the recorder must have taken its own copy
        second = _pad(t, 2, cfg.seed)
        if not remote:
            # Action delay: one new choice even during the last D steps.
            chosen = second[None].copy()
            log.choose([(0, 2)], chosen)
            second = FayntBrain.enqueue(rival, chosen, np.array([t == 0]))[0]
            chosen.fill(-1)
        # Remote returns only the final prepared row, never a choice.
        cursor = env.t
        raw = env.raw_action_view[cursor]
        for i, pad in enumerate((first, second)):
            press(controls[i], pad)
            controls[i].raw_input(raw[0]["players"][i])
            controls[i].flush()
        sent.append(raw[0]["players"][:2].copy())
        before = raw.copy()
        log.pre_step(before)
        before["players"]["buttons"].fill(0)
        env.step(np.ones(1, np.uint8))
        done = env.terminal_view[cursor]["done"].astype(bool)
        applied = raw.copy()
        observe(applied[0])
        log.post_step(env.current_frame, applied, done)
        applied["players"]["buttons"].fill(0)
        if done[0]:
            assert env.terminal_view[cursor]["max_frame_reached"][0]
            break
    else:
        raise AssertionError("no native SIM terminal")
    assert len(sent) > 2 * CHUNK and len(ids) == len(sent) + 1
    return dict(ids=np.asarray(ids), rows=np.stack(rows), items=np.stack(items), sent=np.stack(sent),
                delays=delays, cfg=cfg, remote=remote)


def _record(root, seeds, delays, *, remote=False):
    from farm.run import DATA, RING
    from dwm.data import simlog
    import melee_sim as msl

    configs = [_config(seed) for seed in seeds]
    spec = "phillip:plat/FOX" if remote else f"faynt:10M-Base,delay={delays[1]},own=1,tape=1/FOX"
    rival_sha = sha("plat" if remote else "base")
    metadata = [dict(match_seed=seed, arm="A" if delays[0] else "A0", pseed=1,
                     policy_port=1, stage="BATTLEFIELD", campaign_seed=1, attempt_id=1,
                     code_rev=sha("fixture-code"), simulator_sha256=sha("fixture-sim"),
                     policy_sha256=sha("fixture-policy"), rival_sha256=rival_sha) for seed in seeds]
    if remote:
        metadata[0]["remote_rng"] = dict(seed=seeds[0], batch_size=1, order=[0])
    log = simlog.SimLog(root, match_configs=configs[:1], delays=[delays],
                        kinds=[("present", "phillip" if remote else "faynt")],
                        metadata=metadata[:1], rival_spec=spec, rival_sha=rival_sha,
                        chunk_frames=CHUNK)
    refs = []
    with msl.EnvBatch(batch_size=1, length=RING, action_format="raw",
                      data_dir=str(DATA), ucf_cardinals_1_0_enabled=True) as env:
        for i, cfg in enumerate(configs):
            env.configure_matches([cfg], env_ids=[0])
            if i:
                env.reset_matches([0])
                log.reset(env.current_frame, active=np.ones(1, bool),
                          match_configs=[cfg], metadata=[metadata[i]])
            else:
                env.reset_all()
                log.reset(env.current_frame)
            refs.append(_play(env, log, cfg, i+1, delays, remote))
    log.close()
    manifest = simlog.verify(root)
    assert manifest == simlog.read_manifest(root)
    assert len(manifest["games"]) == len(refs)
    for i, ref in enumerate(refs):
        fragments = manifest["games"][i]["fragments"]
        assert len(fragments) >= 2
        assert sum(part["frames"] for part in fragments) == len(ref["ids"])
        for part in fragments:
            assert file_sha(root / part["file"]) == part["sha256"]
        game = simlog.read_game(root, lane=0, generation=i+1)
        for k, value in metadata[i].items():
            assert game["metadata"][k] == value
        yield game, ref


def recordings(folder):
    for i, d in enumerate(DELAYS):
        seeds = [20008+i]
        if d == 6:
            seeds.append(20014)
        yield from _record(folder / f"local-{d}", seeds, (d, DELAYS[(i+1) % len(DELAYS)]))
    yield from _record(folder / "remote", [20015], (2, 21), remote=True)


def check_game(game, ref):
    from dwm.data.raw_control import PhysicalCodec, decode_raw

    sent = ref["sent"]
    n = len(sent)
    t = np.arange(n+1)
    eq = np.testing.assert_array_equal
    cfg = ref["cfg"]
    for key in ("seed", "stage", "max_frame", "ucf_cardinals_1_0_enabled"):
        assert game["match_config"][key] == getattr(cfg, key)
    assert [p["controller_port"] for p in game["match_config"]["players"]] == [0, 1]
    eq(game["frame_age"], t)
    eq(game["frame_id"], ref["ids"])
    eq(game["reset"], t == 0)
    eq(game["active"], t < n)
    eq(game["done"], t == n)
    eq(game["rows"], ref["rows"])
    eq(game["items"], ref["items"])
    assert game["rows"].shape == (n+1, 2, 33) and game["items"].shape == (n+1, 4, 7)
    mask = game["available_mask"]
    assert mask.shape == (n+1, 2)
    for name in ("sent_raw", "applied_raw"):
        assert game[name].shape == (n+1, 2) and game[name].dtype == sent.dtype
    eq(game["sent_raw"][:-1], sent)
    eq(game["applied_raw"][1:], sent)
    eq(game["sent_raw"][:-1], game["applied_raw"][1:])
    eq(game["applied14"][1:], [[decode_raw(row) for row in pair] for pair in sent])
    assert game["chosen13"].shape == (n+1, 2, 13)
    assert game["chosen14"].shape == game["applied14"].shape == (n+1, 2, 14)
    assert game["application_frame"].shape == (n+1, 2, 2)
    for k in ("rows", "items", "chosen13", "chosen14", "applied14"):
        assert game[k].dtype == np.float32
    for i, d in enumerate(ref["delays"]):
        port = i+1
        count = n-d if i == 0 else (0 if ref["remote"] else n)
        chosen = t < count
        applied = chosen & (t+d+1 <= n)
        eq(game["delay"][:, i], np.full_like(t, d))
        eq(game["decision_id"][:, i], np.where(chosen, t, -1))
        eq(game["application_frame"][:, i, 0], np.where(chosen, t+d+1, -1))
        eq(game["application_frame"][:, i, 1], np.where(applied, t+d+1, -1))
        for k, expected in (("chosen13", chosen), ("chosen14", chosen), ("decision_id", chosen),
                            ("application_frame", applied), ("sent_raw", t < n),
                            ("applied_raw", t > 0), ("applied14", t > 0)):
            assert mask[k].dtype == np.bool_
            eq(mask[k][:, i], expected)
        assert not game["chosen13"][~chosen, i].any()
        assert not game["chosen14"][~chosen, i].any()
        if not count:
            continue
        assert np.count_nonzero(chosen & ~applied) == (d if i else 0)
        codec = PhysicalCodec(port)
        expected = np.stack([_pad(f, port, cfg.seed) for f in range(count)])
        eq(game["chosen13"][:count, i], expected)
        raw = np.zeros(count, dtype=sent.dtype)
        for f, pad in enumerate(expected):
            for name, value in codec.raw(pad).items():
                raw[f][name] = value
        eq(game["chosen14"][:count, i], [decode_raw(row) for row in raw])
        eq(sent[d:, i], raw[:n-d])
        if d:
            eq(sent[:d, i], np.zeros(d, dtype=sent.dtype))


def check_second(game, ref):
    from dwm.data.raw_control import decode_raw
    from dwm.data.simlog import second_perspective

    n = len(ref["sent"])
    assert ref["delays"][1] != ref["delays"][0]
    eq = np.testing.assert_array_equal
    for i, d in enumerate(ref["delays"]):
        for f in range(n):
            view = second_perspective(game, f, port=i+1)
            if (ref["remote"] and i == 1) or f+d >= n:
                # Remote choices are unavailable, and a delayed target must
                # have been applied before or at the terminal observation.
                assert view is None
                continue
            assert view is not None and view["D"] == d
            eq(view["rows"], ref["rows"][f, [i, 1-i]])
            items = ref["items"][f].copy()
            if i:
                live = items[:, 0] > .5
                items[live, 1] = 1 - items[live, 1]
            eq(view["items"], items)
            eq(view["chosen13"], _pad(f, i+1, ref["cfg"].seed))
            q = ref["sent"][f:f+d, i]
            eq(view["own_queue_raw"], q)
            eq(view["own_queue14"], np.asarray([decode_raw(row) for row in q], np.float32).reshape(d, 14))
    if ref["remote"]:
        return
    # Break one necessary observation across a fragment boundary. A valid
    # decision in the first port cannot fill a gap in the other port.
    f = CHUNK - 1
    d = ref["delays"][1]
    missing = [("chosen13", f), ("application_frame", f)]
    if d:
        missing.extend([("sent_raw", f), ("applied_raw", f+1), ("applied14", f+d)])
        reset = game["reset"].copy()
        reset[f+1] = True
        assert second_perspective(dict(game, reset=reset), f) is None
    for k, age in missing:
        mask = game["available_mask"].copy()
        mask[k][age, 1] = False
        broken = dict(game, available_mask=mask)
        assert second_perspective(broken, f) is None
        assert second_perspective(broken, f, port=1) is not None
