#!/usr/bin/env python3
"""Runtime receipt for search rollback and the next SelfPlay wrapper step."""
import argparse, json
from pathlib import Path
import numpy as np
import torch

from pilot import Net, actual_step, fixed_env
from pilot_isolated import CandidateSearch


def public(slots):
    names = ("pos_x", "pos_y", "percent", "stocks", "action_id", "action_frame",
             "speed_air_x_self", "speed_ground_x_self", "speed_y_self",
             "speed_x_attack", "speed_y_attack", "facing", "on_ground", "jumps_left")
    return np.stack([slots[name].astype(np.float64) for name in names], axis=-1)


def active(env):
    while env.frame_id[0] < 0:
        actual_step(env, 0, 0, 4)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); a = p.parse_args()
    torch.manual_seed(1); candidate = Net().eval(); opponent = Net().eval()
    searched = fixed_env(97500, 31, 900, a.source)
    control = fixed_env(97500, 31, 900, a.source)
    try:
        active(searched); active(control)
        # Move the shared real cursor beyond 129 so 128 speculative native
        # steps necessarily exercise Search.restore's ring-wrap path.
        while int(searched.env.t) < 200:
            actual_step(searched, 0, 0, 4); actual_step(control, 0, 0, 4)
        before = searched.env.current_frame[0]["slots"][:2].copy()
        before_t = int(searched.env.t)
        same_root = np.array_equal(public(before), public(control.env.current_frame[0]["slots"][:2]))
        search = CandidateSearch(searched, sims=16)
        search.run(candidate, opponent, 0, False, 97500)
        after_search = searched.env.current_frame[0]["slots"][:2].copy()
        after_t = int(searched.env.t)
        physical_exact = np.array_equal(public(before), public(after_search))
        # The same real wrapper action after branching must agree with a fresh,
        # unbranched environment at the identical public root.
        actual_step(searched, 1, 0, 4); actual_step(control, 1, 0, 4)
        next_search = searched.env.current_frame[0]["slots"][:2].copy()
        next_control = control.env.current_frame[0]["slots"][:2].copy()
        wrapper_next_exact = np.array_equal(public(next_search), public(next_control))
        result = {"schema": "fox_contact_checkpoint_invariance.v1",
                  "compared_fields": ["pos_x", "pos_y", "percent", "stocks", "action_id",
                    "action_frame", "speed_air_x_self", "speed_ground_x_self", "speed_y_self",
                    "speed_x_attack", "speed_y_attack", "facing", "on_ground", "jumps_left"],
                  "same_initial_root": bool(same_root),
                  "physical_root_exact_after_search": bool(physical_exact),
                  "wrapper_next_step_exact": bool(wrapper_next_exact),
                  "raw_cursor_before": before_t, "raw_cursor_after_search": after_t,
                  "ring_length": int(searched.env.length),
                  "raw_pending_reset_after_search": ([bool(x) for x in searched.env._pending_reset]
                                                       if hasattr(searched.env, "_pending_reset") else None),
                  "max_public_delta_after_search": float(np.max(np.abs(public(before)-public(after_search)))),
                  "max_public_delta_next_step": float(np.max(np.abs(public(next_search)-public(next_control))))}
        a.out.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
        print(json.dumps(result, sort_keys=True))
        if not (same_root and physical_exact and wrapper_next_exact): raise SystemExit(1)
    finally:
        searched.close(); control.close()


if __name__ == "__main__": main()
