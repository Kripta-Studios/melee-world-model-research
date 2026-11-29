"""Independent pre-gameplay throughput control for the frozen Faynt CPU path."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import torch
from transformers import AutoModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = AutoModel.from_pretrained(
        str(args.weights), trust_remote_code=True).eval().cpu()
    state = model.example_inputs(1, None, device="cpu")["game_state_t"]
    current = state.p0.controller
    cache = model.init_cache(1, device="cpu")
    generator = torch.Generator(device="cpu").manual_seed(0)
    timings = []
    with torch.inference_mode():
        for index in range(args.warmup + args.steps):
            started = time.perf_counter()
            output = model.step(
                game_state_t=state, controller_t=current, cache=cache,
                reset_mask=torch.tensor([index == 0]), temperature=1.0,
                generator=generator)
            cache = output.cache
            greedy = model.policy.controller_head(output.hidden_states, current)
            output.controller.as_packed_tensor().reshape(-1).float().cpu().numpy()
            greedy.controller_state.as_packed_tensor().reshape(-1).float().cpu().numpy()
            elapsed = time.perf_counter() - started
            if index >= args.warmup:
                timings.append(elapsed)
    ordered = sorted(timings)
    payload = {
        "schema": "faynt_cpu_pregame_throughput.v1",
        "threads": 1,
        "warmup": args.warmup,
        "steps": args.steps,
        "mean_ms": 1000 * statistics.mean(timings),
        "median_ms": 1000 * statistics.median(timings),
        "p95_ms": 1000 * ordered[int(0.95 * (len(ordered) - 1))],
        "max_ms": 1000 * max(timings),
    }
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
