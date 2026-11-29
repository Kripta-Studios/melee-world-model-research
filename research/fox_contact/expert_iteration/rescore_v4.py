"""Re-evaluate frozen search choices against independent opponent response draws."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from pilot_v4 import NetV3, features_v3, open_root, table


def load_net(path):
    net = NetV3()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    receipt = (args.run / "result.json").read_bytes()
    data = json.loads(receipt)
    initial = load_net(args.run / "snapshot_initial.pt")
    candidate = load_net(args.run / "snapshot_cycle3.pt")
    rows = []
    for spec in data["holdout_pool"]:
        g = spec["guided_search"]["selected"]
        u = spec["uniform_search"]["selected"]
        delta = 0.0
        if g != u:
            env = open_root(initial, initial, spec, args.source)
            try:
                raw = env.env
                root = raw.current_frame[0]["slots"][:2].copy()
                expected = np.asarray(spec["features"], dtype=np.float32)
                np.testing.assert_array_equal(features_v3(root, spec["side"], spec["stage"]), expected)
                scores, _ = table(raw, raw.checkpoint(0), root, candidate, initial, spec["side"],
                                  spec["stage"], [g, u], 32, 10, 5510000 + spec["seed"])
                delta = float(np.mean(np.asarray(scores[g]) - scores[u]))
            finally:
                env.close()
        rows.append({"seed": spec["seed"], "guided": g, "uniform": u, "delta": delta})
    deltas = np.asarray([row["delta"] for row in rows])
    print(json.dumps({"receipt_sha256": hashlib.sha256(receipt).hexdigest(), "responses_per_action": 32,
                      "roots": len(rows), "different_choices": sum(r["guided"] != r["uniform"] for r in rows),
                      "better": int((deltas > 1e-6).sum()), "worse": int((deltas < -1e-6).sum()),
                      "tied": int((np.abs(deltas) <= 1e-6).sum()),
                      "mean_delta": float(deltas.mean()), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
