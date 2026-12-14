"""Fixed technical fixtures. No generation on import or while loading a test."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

from dwm.registry.records import canonical, file_sha, publication, records, sha, tree, utc

SEEDS = (20008, 20009)
STAGES = ("BATTLEFIELD", "FINAL_DESTINATION")
COUNT = 2000


def sentinel(game):
    """Known three-way quantization of one field in the opponent's state."""
    return int(np.digitize(game.p1.x, [-8., 8.]))


class Identity:
    def __call__(self, x):
        return x.clone() if hasattr(x, "clone") else x.copy()

    def predict(self, state, own_queue, **kwargs):
        return self(state)


class AddControl(Identity):
    def predict(self, state, own_queue, **kwargs):
        x = self(state)
        x[..., :own_queue.shape[-1]] += own_queue.sum(axis=-2)
        return x


def fixture_tape(n=COUNT):
    """Independent counter-based reference for a fixed two-game slice."""
    result = np.empty((n, 2, 2), dtype=np.float64)
    for k, head in enumerate(("buttons", "main_stick")):
        key = int.from_bytes(hashlib.sha256(canonical([1, "policy", head])).digest()[:16], "little")
        for t in range(n):
            for lane, seed in enumerate(SEEDS):
                result[t, lane, k] = np.random.Generator(
                    np.random.Philox(key=key, counter=(seed, t, 0, 0))).random()
    return result


def require_fixtures():
    from dwm.registry.runtime import preflight
    preflight()
    reg = Path(os.environ["DWM_REG"])
    states = {row["task"]: row["estado"] for row in records(reg / "task_log.jsonl")}
    if states.get("T-F0-07") != "DONE":
        raise RuntimeError("fixtures use the smoke range only after T-F0-07")
    from dwm.contract import SEED_RANGES
    if not all(SEED_RANGES["F0-smoke"][0] <= s <= SEED_RANGES["F0-smoke"][1] for s in SEEDS):
        raise RuntimeError("unregistered smoke seeds")


def simulation(count=COUNT, patterns=("walk", "jump16")):
    """Capture native state, events and both time axes around each SIM step."""
    require_fixtures()
    import melee
    import melee_sim as msl
    from farm.common import Frame
    from farm.run import DATA, RING, TIMER, Player, brain
    from melee_llm.sim.slippi import Encoder
    from melee_llm.sim.state import SIM_STAGE
    stages = [melee.Stage[s] for s in STAGES]
    encoders = [Encoder(stage, [1, 2]) for stage in stages]
    bots = []
    for port, pattern in enumerate(patterns, 1):
        p = Player.parse(f"scripted:{pattern}/FOX")
        bots.append(brain(p.kind, p.spec, [(lane, port) for lane in range(2)], 1, False, False))
    env = msl.EnvBatch(batch_size=2, length=RING, action_format="raw", data_dir=str(DATA),
                       ucf_cardinals_1_0_enabled=True)
    try:
        env.configure_matches([msl.MatchConfig(stage=SIM_STAGE[stage], seed=seed, max_frame=TIMER,
            ucf_cardinals_1_0_enabled=True,
            players=tuple(msl.PlayerConfig(melee.Character.FOX.value, controller_port=i) for i in range(2)))
            for seed, stage in zip(SEEDS, stages)])
        env.reset_all()
        active = np.ones(2, bool)
        current = np.zeros(2, dtype=env.raw_action_view.dtype)
        chosen = np.empty((count, 2, 2, 13), np.float32)
        sent = np.zeros((count, 2), dtype=current.dtype)
        applied = np.zeros_like(sent)
        obs = np.zeros((count, 2), dtype=env.current_frame.dtype)
        events, offsets = bytearray(), [0]
        for t in range(count):
            if env.t == env.length:
                env.reset_cursor()
            obs[t] = env.current_frame
            applied[t] = current
            for lane, encoder in enumerate(encoders):
                events.extend(encoder.frame(obs[t, lane], applied[t, lane] if t else None))
                offsets.append(len(events))
            frame = Frame(obs[t], applied[t], np.full(2, t > 0), np.full(2, t == 0), active)
            raw = env.raw_action_view[env.t]
            for i, bot in enumerate(bots):
                raw["players"][:, i] = bot.act(frame)
                chosen[t, :, i] = bot.chosen
            sent[t] = raw
            cursor = env.t
            env.step(active.astype(np.uint8))
            if env.terminal_view[cursor]["done"].any():
                raise RuntimeError(f"scripted fixture terminated at frame {t}")
            current[:] = raw
        return dict(obs=obs, chosen=chosen, sent=sent, applied=applied,
                    events=np.frombuffer(events, dtype=np.uint8), offsets=np.asarray(offsets, np.int64))
    finally:
        env.close()


def traj_hash(trace):
    digest = hashlib.sha256()
    for name in ("obs", "sent", "applied", "chosen", "events", "offsets"):
        data = np.ascontiguousarray(trace[name])
        digest.update(canonical([name, data.shape, data.dtype.descr]))
        digest.update(data.tobytes())
    return digest.hexdigest()


def locations():
    return Path(os.environ["DWM_DATA"]) / "fixtures", Path(os.environ["DWM_REG"]) / "baselines"


def load_fixture(name):
    if name not in ("trace_v1", "tape_v1"):
        raise ValueError(name)
    directory, baselines = locations()
    meta = json.loads((baselines / (name + ".json")).read_text())
    path = directory / (name + ".npz")
    if path.is_symlink() or file_sha(path) != meta["sha256"]:
        raise ValueError("fixture checksum mismatch")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def frames(trace):
    from farm.common import Frame
    for i, obs in enumerate(trace["obs"]):
        events = {lane: trace["events"][slice(*trace["offsets"][2*i+lane:2*i+lane+2])].tobytes()
                  for lane in range(2)}
        yield Frame(obs, trace["applied"][i], np.full(2, i > 0), np.full(2, i == 0), np.ones(2, bool), events)


def replay_source(root):
    root = Path(root)
    farm = Path(os.environ["G"])
    original = farm / "melee-llm-base"
    if root not in (original, farm / "melee-llm-dwm") or root.resolve(strict=True) != root:
        raise ValueError("unapproved fixture checkout")
    if (root / "vendor").resolve(strict=True) != (farm / "melee-llm/vendor").resolve(strict=True):
        raise RuntimeError("foreign vendor for replay")
    if root == original:
        base = json.loads((locations()[1] / "m_base_tree.json").read_text())
        if sha(tree(root)) != base["sha256"]:
            raise RuntimeError("baseline tree changed")
    return root


def replay():
    """Run the actual gate from the selected checkout on the frozen exogenous trace."""
    from farm import faynt
    from melee_llm.bots import neutral2_policy
    require_fixtures()
    repo = replay_source(os.environ["DWM_FIXTURE_SOURCE"])
    for mod in (faynt, neutral2_policy):
        if not Path(mod.__file__).resolve().is_relative_to(repo):
            raise RuntimeError("mixed checkout in fixture replay")
    trace, tape = load_fixture("trace_v1"), load_fixture("tape_v1")["u"]
    seats = [(0, 1), (1, 1)]
    br = faynt.FayntBrain("neutral2:10M-Arena,delay=0,own=1", seats, 1, False, False)
    controls = [faynt.FayntBrain(f"faynt:10M-Arena,delay=0,own={own}", seats, 1, False, False)
                for own in (0, 1)]
    selected, calls, feedback, action = [], [], 0, 0
    original = neutral2_policy.select

    def counted(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result[1])
        return result

    neutral2_policy.select = counted
    try:
        for i, frame in enumerate(frames(trace)):
            calls.clear()
            # Historical EagerStep has one torch generator per batch. For the
            # three readers use precisely the same exogenous seed each frame.
            seed = int.from_bytes(hashlib.sha256(tape[i].tobytes()).digest()[:8], "little")
            for bot in (br, *controls):
                bot.step.generator.manual_seed(seed)
                bot.act(frame)
            if len(calls) != len(seats):
                raise RuntimeError("incomplete neutral2 coverage")
            selected.extend([i, lane] for lane, reason in enumerate(calls) if reason == "greedy_low_confidence")
            for x, y in zip(*(b.last_read for b in controls)):
                feedback += int(x.p0.controller != y.p0.controller)
            action += int(np.any(controls[0].queued[:, -1] != controls[1].queued[:, -1], axis=1).sum())
    finally:
        neutral2_policy.select = original
    return dict(greedy=selected, count=len(selected), compared=COUNT * len(seats),
                read_differences=feedback, action_differences=action)


def _replay_environment(root):
    return dict(os.environ, DWM_FIXTURE_SOURCE=str(root), PYTHONPATH=os.pathsep.join(map(str, (
        root / "train", root, os.environ["DWM"], os.environ["MELEE_SIM"]))))


def replay_checkout(root):
    from contextlib import nullcontext
    root = replay_source(root)
    env = _replay_environment(root)
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "comparison.json"
        settings = nullcontext(env)
        if os.environ.get("DWM_CLOUD_WORKER"):
            from dwm.cloud.runtime import ROOT, worker
            from dwm.cloud.replay import child
            worker()
            settings = child(ROOT, root, Path(tmp), env)
        with settings as process_env:
            subprocess.run([sys.executable, "-m", "dwm.fixtures", "replay", str(result)],
                           cwd=root, env=process_env, check=True)
        return json.loads(result.read_text())


def record():
    require_fixtures()
    directory, baselines = locations()
    directory.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ["G"]) / "melee-llm-base"
    base = json.loads((baselines / "m_base_tree.json").read_text())["sha256"]
    if sha(tree(root)) != base:
        raise RuntimeError("baseline tree changed")
    for name, make in (("tape_v1", lambda: dict(u=fixture_tape())), ("trace_v1", simulation)):
        path, meta = directory / (name + ".npz"), baselines / (name + ".json")
        if meta.exists():
            load_fixture(name)
            continue
        data = make()
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
        summary = dict(sha256=file_sha(path), fecha_utc=utc(), frames=COUNT, seeds=SEEDS, stages=STAGES, tree=base)
        if name == "trace_v1":
            summary["traj_hash"] = traj_hash(data)
        publication(meta, canonical(summary))
    target = baselines / "T-REG-02.json"
    if not target.exists():
        scores = replay_checkout(root)
        publication(target, canonical(dict(scores, fecha_utc=utc(), tree=base,
            trace_sha=file_sha(directory / "trace_v1.npz"), tape_sha=file_sha(directory / "tape_v1.npz"))))
    scores = json.loads(target.read_text())
    if not (baselines / "T-D0-02.json").exists():
        publication(baselines / "T-D0-02.json", canonical(dict(
            fecha_utc=utc(), tree=base, trace_sha=scores["trace_sha"], tape_sha=scores["tape_sha"],
            read=scores["read_differences"] / scores["compared"],
            action=scores["action_differences"] / scores["compared"], compared=scores["compared"])))
    print("verified", base, "gate frames", scores["count"])


if __name__ == "__main__":
    if sys.argv[1:] == ["record"]:
        record()
    elif len(sys.argv) == 3 and sys.argv[1] == "replay":
        publication(sys.argv[2], canonical(replay()))
    else:
        raise SystemExit("use record or replay OUTPUT")
