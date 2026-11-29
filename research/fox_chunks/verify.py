#!/usr/bin/env python3
"""Independent CPU verifier for parity, hashes and metric recomputation."""
from __future__ import annotations
import argparse, hashlib, json, platform, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""): h.update(block)
    return h.hexdigest()


def require(ok, message):
    if not ok: raise AssertionError(message)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=ROOT / "verification.json")
    args = ap.parse_args()
    control = json.loads((ROOT / "train/control/run.json").read_text())
    chunk = json.loads((ROOT / "train/chunk/run.json").read_text())
    equal = ["initial_checkpoint_sha256", "initial_state_sha256", "steps", "sampled_tokens", "contains_test",
             "parameters", "batch", "context", "horizons", "device", "precision",
             "ordered_train_windows_sha256", "ordered_validation_windows_sha256", "target_count_per_horizon",
             "optimizer", "scheduler", "data_sha256"]
    for key in equal: require(control[key] == chunk[key], f"training parity failed: {key}")
    require(control["arm"] == "next_control" and chunk["arm"] == "chunk_4_8", "arm labels")
    paths = {"initial": ROOT / "checkpoints/initial.pt", "next_control": ROOT / "checkpoints/next_control.pt",
             "chunk_4_8": ROOT / "checkpoints/chunk_4_8.pt"}
    require(sha(paths["initial"]) == control["initial_checkpoint_sha256"], "initial hash")
    require(sha(paths["next_control"]) == control["checkpoint_sha256"], "control hash")
    require(sha(paths["chunk_4_8"]) == chunk["checkpoint_sha256"], "chunk hash")
    offline = json.loads((ROOT / "offline/result.json").read_text())
    require(offline["control_sha256"] == control["checkpoint_sha256"], "offline control hash")
    require(offline["chunk_sha256"] == chunk["checkpoint_sha256"], "offline chunk hash")
    require(offline["target_count_per_horizon"] == 32768, "offline target count")
    c, q = offline["metrics"]["next_control"], offline["metrics"]["chunk_4_8"]
    offline_delta = {"chunk_minus_control_autoregressive_exact_h1": q["autoregressive_exact_h1"] - c["autoregressive_exact_h1"],
                     "chunk_minus_control_autoregressive_mean_exact_h4_h8": q["autoregressive_mean_exact_h4_h8"] - c["autoregressive_mean_exact_h4_h8"],
                     "chunk_minus_control_teacher_forced_nll_h1": q["teacher_forced_nll_h1"] - c["teacher_forced_nll_h1"]}
    sim = json.loads((ROOT / "simulator/result.json").read_text())
    require(sim["control_sha256"] == control["checkpoint_sha256"] and sim["chunk_sha256"] == chunk["checkpoint_sha256"], "sim checkpoint hashes")
    require(sim["opponent"]["sha256"] == control["checkpoint_sha256"], "opponent pin")
    require(len(sim["runs"]) == 32 and len(sim["pairs"]) == 16, "sim cell counts")
    for seed in sim["seeds"]:
        for side in (0, 1):
            rows = [r for r in sim["runs"] if r["seed"] == seed and r["candidate_side"] == side]
            require(len(rows) == 2 and len({r["root_frame_sha256"] for r in rows}) == 1, "paired root")
    for arm in ("next_control", "chunk_4_8"):
        rows = [r for r in sim["runs"] if r["arm"] == arm]
        for key in ("stock_differential", "damage_differential", "proxy_reward"):
            got = statistics.fmean(r["metrics"][key] for r in rows)
            require(abs(got - sim["summary"][arm][f"mean_{key}"]) < 1e-12, f"sim mean {arm}/{key}")
        for key in ("contacts", "unique_actions", "transition_frequency", "interruptions", "wall_seconds"):
            got = statistics.fmean(r[key] for r in rows)
            require(abs(got - sim["summary"][arm][f"mean_{key}"]) < 1e-12, f"sim mean {arm}/{key}")
    for hash_file in ("PREREG.sha256", "PREREG_AMENDMENT_1.sha256"):
        for line in (ROOT / hash_file).read_text().splitlines():
            expected, name = line.split(None, 1)
            require(sha(ROOT / name.strip()) == expected, f"frozen hash {hash_file}/{name}")
    artifact_names = ["PREREG.md", "prereg.json", "PREREG.sha256", "PREREG_AMENDMENT_1.md",
                      "train/model.py", "train/train.py", "adapter/adapter.py", "adapter/dolphin_adapter.py",
                      "adapter/test_adapter.py",
                      "offline/evaluate.py", "offline/result.json", "simulator/run.py", "simulator/result.json",
                      "simulator/FIRST_ATTEMPT.md", "checkpoints/initial.pt", "checkpoints/next_control.pt",
                      "checkpoints/chunk_4_8.pt"]
    report = {"schema": "fox_chunks_verification_v1", "status": "PASS", "machine_role": "E1 CPU independent verifier",
              "runtime": {"platform": platform.platform(), "python": platform.python_version()},
              "training_parity_fields": equal, "offline_recomputed_deltas": offline_delta,
              "simulator_recomputed_pairs": 16, "artifact_sha256": {name: sha(ROOT / name) for name in artifact_names}}
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__": main()

