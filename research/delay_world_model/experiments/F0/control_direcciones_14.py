"""Allocation sensitivity of native checkpoints, independent of campaign results.

Two separate CPU processes replay the T-SHADOW-06 fixture. An EnvBatch
checkpoint is only ever rolled back on the match that produced it. For the
third, common destination use the portable save/restore API exclusively.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

REV = "58d7ffc9c270e44dfdad2b904a5d8a80c9522083c364c5a5b5ebe464842bc6d6"
ANCHOR, LAST = 777, 1377
HERE = Path(__file__).resolve().parent


def require(cond, label):
    if not cond:
        raise ValueError(label)


def match_ids(a, b):
    require(a == b, "different replay position")


def confirm_negative(a, b):
    try:
        match_ids(a, b)
    except ValueError as exc:
        require(str(exc) == "different replay position", "wrong reason")
        return
    raise AssertionError("incorrect replay identity accepted")


def replay():
    import numpy as np
    from dwm.registry.records import code_revision, canonical
    from dwm.data.leak import authority
    from dwm.fixtures import load_fixture, require_fixtures
    authority()
    require(__debug__ and code_revision() == REV and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
            "expected the pinned CPU environment")
    require_fixtures()
    tests = Path(os.environ["MD"]) / "train/tests"
    sys.path.insert(0, str(tests))
    from test_shadow import _batch, _advance, _config, _at_common_address
    from farm.checkpoint_es import _compare
    from farm.native_image import Image
    from dwm.fixtures import SEEDS, STAGES
    trace = load_fixture("trace_v1")
    sent, obs = trace["sent"], trace["obs"]
    streams = {key: sha256() for key in ("reference", "copy", "common", "actions", "observable",
                                          "terminals", "masks", "schedule")}
    raw_changes = inversions = pairs = 0

    def step(env, t):
        mask = np.ones(2, dtype=bool)
        done = _advance(env, sent[t], mask)
        require(mask.all(), "unexpected mask change")
        require(not done.any(), "unexpected terminal")
        require(env.current_frame.tobytes() == obs[t+1].tobytes(), "fixture continuity")
        return done.tobytes(), mask.tobytes()

    with _batch() as left, _batch() as right, _batch(1) as common:
        common.configure_matches([_config(0)])
        common.reset_all()
        for env in (left, right):
            env.configure_matches([_config(0), _config(1)])
            env.reset_all()
        for t in range(ANCHOR):
            step(left, t)
        for t in range(13):
            step(right, t)
        require(_at_common_address(common, left.save(0)) !=
                _at_common_address(common, right.save(0)), "different times collapse")
        right.copy_matches_from(left, [0, 1], [0, 1])
        right.reset_cursor()
        right.observe()
        for t in range(ANCHOR, LAST + 1):
            require(left.t == (t-1) % 1024 + 1 and right.t == t - ANCHOR, "cursor")
            original = left.current_frame.tobytes()
            require(original == right.current_frame.tobytes() == obs[t].tobytes(), "observable")
            streams["observable"].update(original)
            for lane in (0, 1):
                def identity(env, frame):
                    return (lane, int(SEEDS[lane]), STAGES[lane], 1, frame,
                            sha256(sent[t-1, lane].tobytes()).hexdigest(),
                            sha256(env.current_frame[lane].tobytes()).hexdigest())

                origin = identity(left, left.t + (1024 if t > 1024 else 0))
                replica = identity(right, right.t + ANCHOR)
                match_ids(origin, replica)
                if t == ANCHOR:
                    for idx in (0, 1, 2, 3, 4, 5, 6):
                        wrong = list(replica)
                        wrong[idx] = None
                        confirm_negative(origin, tuple(wrong))
                streams["schedule"].update(canonical(origin))
                images = []
                for key, env in (("reference", left), ("copy", right)):
                    raw = env.checkpoint(lane)
                    env.rollback(lane, raw)
                    after = env.checkpoint(lane)
                    same, h1, h2 = _compare(raw, after)
                    require(same and h1 == h2 and raw.tobytes() == after.tobytes(), "rollback bytes")
                    require(env.current_frame.tobytes() == original, "rollback observation")
                    streams[key].update(h1)
                    if t in (ANCHOR, LAST):
                        corrupt = after.copy()
                        corrupt[-1] ^= 1
                        require(not _compare(raw, corrupt)[0], "undetected capacity mutation")
                    images.append((raw, env.save(lane)))
                (x, a), (y, b) = images
                require(Image(a).arena != Image(b).arena, "shared native allocation")
                raw_changes += int(not _compare(x, y)[0])
                u, v = _at_common_address(common, a), _at_common_address(common, b)
                require(u == v and sha256(u).digest() == sha256(v).digest(), "relocated state")
                require((a, b) == (left.save(lane), right.save(lane)), "changed source")
                streams["common"].update(sha256(u).digest())
                if t in (ANCHOR, LAST):
                    for env, moved, before in ((left, u, a), (right, v, b)):
                        # All checks of the local checkpoint precede restore. It is
                        # invalid after this call and never used again.
                        env.restore(lane, moved)
                        require(env.save(lane) == before, "irreversible save relocation")
                        require(env.current_frame.tobytes() == original, "changed observation")
                        inversions += 1
                pairs += 1
            if t < LAST:
                a, b = step(left, t), step(right, t)
                require(a == b, "termination or mask")
                streams["actions"].update(sent[t].tobytes())
                streams["terminals"].update(a[0])
                streams["masks"].update(a[1])

    require(pairs == 1202 and inversions == 8 and raw_changes == pairs, "coverage")
    authority()
    require(code_revision() == REV, "changed revision")
    return dict(pairs=pairs, steps=LAST-ANCHOR, inversions=inversions, raw_changes=raw_changes,
                negatives_identity=14, negatives_capacity=8, kernel=platform.release(),
                **{k: v.hexdigest() for k, v in streams.items()})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--guardar", action="store_true")
    args = parser.parse_args()
    require(__debug__, "run without -O")
    if args.child:
        require(not args.guardar, "child cannot publish")
        print("EVIDENCE " + json.dumps(replay(), sort_keys=True))
        return
    from dwm.registry.records import code_revision, canonical, sha, file_sha, publication, utc
    require(code_revision() == REV and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "revision or GPU")
    runs = []
    for _ in range(2):
        subprocess.run(["bash", "scripts/mem_guard.sh", "--auto", "--jobs", "1"], check=True)
        subprocess.run([sys.executable, "-B", "-m", "dwm.registry.runtime"], check=True)
        result = subprocess.run([sys.executable, "-B", __file__, "--child"],
                                check=True, text=True, stdout=subprocess.PIPE)
        line, = [s for s in result.stdout.splitlines() if s.startswith("EVIDENCE ")]
        runs.append(json.loads(line.removeprefix("EVIDENCE ")))
        print("checked", len(runs), "pairs", runs[-1]["pairs"], "raw changes", runs[-1]["raw_changes"])
    for key in ("observable", "actions", "terminals", "masks", "schedule", "kernel"):
        require(runs[0][key] == runs[1][key], "cross-process " + key)
    require(code_revision() == REV, "revision after replay")
    report = dict(schema="dwm/F0/address-control/1", utc=utc(), source=file_sha(__file__),
                  revision=REV, fixture="trace_v1", anchor=ANCHOR, end=LAST, runs=runs,
                  same_reference_digest_across_processes=runs[0]["reference"] == runs[1]["reference"])
    if args.guardar:
        output = HERE / ("control_direcciones_" + sha(report)[:16] + ".json")
        publication(output, canonical(report))
        require(file_sha(output) == sha(report), "publication")
        print(output.name, sha(report))
    print("observable", runs[0]["observable"], "cross-process raw equal",
          report["same_reference_digest_across_processes"])


if __name__ == "__main__":
    main()
