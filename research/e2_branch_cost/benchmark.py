#!/usr/bin/env python3
"""Bounded portable save/restore branching-cost benchmark for melee-brute."""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import struct
import time

from melee_brute import A, B, R, X, Z, fox, pad


CANDIDATES = [
    ("wait", pad()),
    ("in", pad(x=80)),
    ("out", pad(x=-80)),
    ("shine", pad(B, y=-80)),
    ("jab", pad(A)),
    ("hop", pad(X)),
    ("shield", pad(R, r=255)),
    ("grab", pad(Z)),
]
HORIZONS = (1, 8, 32, 120)
CANDIDATE_BUDGETS = (1, 4, 8)
_PADS = struct.Struct("<HbbbbBBHbbbbBB")


class PortableMatch:
    """The public portable EnvBatch path, without Match's Linux-only brute handle."""

    def __init__(self, p1="FOX", p2="FOX", stage="FINAL_DESTINATION", seed=0,
                 data_dir=None):
        import melee_sim as msl
        from melee_sim import _native
        char = lambda value: int(msl.Character[value] if isinstance(value, str) else value)
        self.env = env = msl.EnvBatch(batch_size=1, length=64, action_format="raw",
                                     data_dir=data_dir)
        players = tuple(msl.PlayerConfig(char(value), controller_port=index)
                        for index, value in enumerate((p1, p2)))
        env.configure_match(stage=int(msl.Stage[stage]), seed=seed,
                            max_frame=8 * 60 * 60, players=players)
        env.reset_all()
        buffers = env.buffers
        self._step = _native.library().msl_batch_step_masked
        self._actions = (ctypes.c_char * buffers.action.nbytes).from_address(
            buffers.action.ctypes.data)
        self._rows = [
            (t * buffers.action.strides[0], _native.pointer(buffers.action[t]),
             _native.pointer(buffers.gamestate[t + 1]),
             _native.pointer(buffers.terminal[t]))
            for t in range(env.length)
        ]

    def close(self):
        self.env.close()

    def players(self):
        slots = self.env.current_frame[0]["slots"]
        return slots[0], slots[1]

    @property
    def frame(self):
        return int(self.env.current_frame[0]["frame_id"])

    def step(self, p1=(0, 0, 0, 0, 0, 0, 0), p2=(0, 0, 0, 0, 0, 0, 0),
             frames=1):
        from melee_sim import _native
        env = self.env
        for _ in range(frames):
            if env.t >= env.length:
                env.reset_cursor()
            offset, inputs, state, terminal = self._rows[env.t]
            _PADS.pack_into(self._actions, offset, *p1, *p2)
            if self._step(env._handle, inputs, None, state, terminal):
                raise RuntimeError("the simulator could not play the frame")
            env.t += 1

    def start(self):
        for _ in range(600):
            p1, p2 = self.players()
            if (self.frame >= 0 and int(p1["action_id"]) == 14
                    and int(p2["action_id"]) == 14):
                return
            self.step()
        raise RuntimeError("the match did not reach its first free frame")

    def save(self):
        return self.env.save(0)

    def load(self, state):
        self.env.restore(0, state)
        if self.env.t >= self.env.length:
            self.env.reset_cursor()
        self.env.observe()


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - position) + ordered[hi] * (position - lo)


def summary_ns(values: list[int]) -> dict:
    micros = [value / 1_000 for value in values]
    return {
        "samples": len(values),
        "mean_us": statistics.fmean(micros),
        "p50_us": statistics.median(micros),
        "p95_us": percentile(micros, 0.95),
        "min_us": min(micros),
        "max_us": max(micros),
    }


def rollout(match: PortableMatch, first, horizon: int) -> None:
    match.step(first)
    if horizon > 1:
        match.step(frames=horizon - 1)


def time_call(fn, samples: int) -> list[int]:
    values = []
    gc.collect()
    gc.disable()
    try:
        for _ in range(samples):
            start = time.perf_counter_ns()
            fn()
            values.append(time.perf_counter_ns() - start)
    finally:
        gc.enable()
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()

    match = PortableMatch("FOX", "FOX", "FINAL_DESTINATION", seed=20261129,
                          data_dir=args.data_dir)
    try:
        root = fox.corner(match, gap=11.5, hop=9)
        match.load(root)
        root_roundtrip_exact = match.save() == root
        state = match.players()
        root_observation = {
            "frame": match.frame,
            "p1": {"x": float(state[0]["pos_x"]), "y": float(state[0]["pos_y"]),
                   "percent": float(state[0]["percent"]),
                   "action": int(state[0]["action_id"])},
            "p2": {"x": float(state[1]["pos_x"]), "y": float(state[1]["pos_y"]),
                   "percent": float(state[1]["percent"]),
                   "action": int(state[1]["action_id"])},
        }

        # Warm the exact paths before collecting any sample.
        for _ in range(5):
            match.load(root)
            rollout(match, CANDIDATES[0][1], 8)
            match.load(root)

        # Baseline: execute one controller frame, with no hypothetical branch.
        baseline = []
        for _ in range(200):
            match.load(root)  # reset is deliberately outside the timed no-search baseline
            baseline.extend(time_call(lambda: match.step(CANDIDATES[0][1]), 1))

        match.load(root)
        save_samples = time_call(match.save, 100)
        restore_samples = time_call(lambda: match.load(root), 100)

        latency = {}
        for horizon in HORIZONS:
            for budget in CANDIDATE_BUDGETS:
                selected = CANDIDATES[:budget]

                def decision():
                    decision_root = match.save()
                    for _, action in selected:
                        match.load(decision_root)
                        rollout(match, action, horizon)
                        # Materialize the public endpoint used by a real evaluator.
                        players = match.players()
                        _ = (float(players[0]["percent"]), float(players[1]["percent"]))
                    match.load(decision_root)

                samples = []
                for _ in range(args.repeats):
                    match.load(root)  # identical causal root, outside timed decision
                    samples.extend(time_call(decision, 1))
                latency[f"k{budget}_h{horizon}"] = {
                    "candidate_budget": budget,
                    "horizon_frames": horizon,
                    "simulated_frames": budget * horizon,
                    **summary_ns(samples),
                }

        exactness = {}
        for horizon in HORIZONS:
            endpoint_hashes = []
            repeat_equal = []
            for name, action in CANDIDATES:
                match.load(root)
                rollout(match, action, horizon)
                first = match.save()
                match.load(root)
                rollout(match, action, horizon)
                second = match.save()
                repeat_equal.append(first == second)
                endpoint_hashes.append((name, hashlib.sha256(first).hexdigest()))
            exactness[str(horizon)] = {
                "all_repeat_byte_equal": all(repeat_equal),
                "unique_candidate_endpoints": len({item[1] for item in endpoint_hashes}),
                "endpoint_sha256": dict(endpoint_hashes),
            }

        output = {
            "schema": "e2_melee_brute_branch_cost.v1",
            "scope": "portable savestate branching cost; no value/regret estimate",
            "platform": {"system": platform.system(), "machine": platform.machine(),
                         "python": platform.python_version()},
            "root": {
                "construction": "fox.corner(gap=11.5, hop=9) on Fox/Fox Final Destination",
                "match_seed": 20261129,
                "savestate_bytes": len(root),
                "savestate_sha256": hashlib.sha256(root).hexdigest(),
                "save_load_save_byte_equal": root_roundtrip_exact,
                "observation": root_observation,
            },
            "budget": {
                "candidate_names_in_order": [name for name, _ in CANDIDATES],
                "candidate_counts": list(CANDIDATE_BUDGETS),
                "horizon_frames": list(HORIZONS),
                "decision_samples_per_cell": args.repeats,
            },
            "baseline_no_search_one_frame": summary_ns(baseline),
            "primitive_latency": {
                "save": summary_ns(save_samples),
                "restore_and_observe": summary_ns(restore_samples),
            },
            "branch_decision_latency": latency,
            "causal_replay_check": exactness,
            "contract": {
                "portable_save_restore": "available and exercised",
                "fast_write_protected_takeback": "upstream contract says Linux-only; not invoked on Darwin",
                "forced_search": "upstream contract says Linux-only; not invoked on Darwin",
            },
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
        print(json.dumps({
            "baseline_p50_us": output["baseline_no_search_one_frame"]["p50_us"],
            "save_p50_us": output["primitive_latency"]["save"]["p50_us"],
            "restore_p50_us": output["primitive_latency"]["restore_and_observe"]["p50_us"],
            "cells": len(latency), "exact": all(
                item["all_repeat_byte_equal"] for item in exactness.values()),
        }, sort_keys=True))
    finally:
        match.close()


if __name__ == "__main__":
    main()
