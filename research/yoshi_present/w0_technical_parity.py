"""Supplemental like-for-like numeric parity for W0; does not alter the historical gate."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E1 = ROOT / "pilot" / "e1"
for path in (HERE, ROOT, E1):
    sys.path.insert(0, str(path))

import w0_adapter as W
from w0_parity import decode_h1, technical_parity


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default=str(HERE / "w0_technical_parity_result.json"))
    p.add_argument("--samples", type=int, default=64)
    a = p.parse_args()

    import torch
    import data as DT
    import e1common as E

    torch.set_num_threads(2)
    predictor = W.DirectH1Predictor(a.checkpoint, Path(a.cache) / "vocab.json", threads=2)
    arrs, games = DT.load_cache(a.cache, splits=("val",), max_games={"val": 1},
                                context="W0 same-batch technical parity")
    block = DT.Block(arrs, games, device="cpu")
    game = block.games[0]
    cand = np.arange(predictor.hist - 1, game["n"] - 1, dtype=np.int64)
    n = min(a.samples, len(cand))
    f = cand[np.linspace(0, len(cand) - 1, n, dtype=np.int64)]
    idx = torch.as_tensor(game["lstart"] + f)
    win_a = DT.gather(block.R, idx, -(predictor.hist - 1), 1).contiguous()
    own = block.R[idx + 1, 0, E.CTRL0:E.CTRL0 + E.N_CTRL].numpy()
    opp = block.R[idx, 1, E.CTRL0:E.CTRL0 + E.N_CTRL].numpy()
    u_np = np.stack([W.causal_h1_controls(own[k], opp[k], predictor.model.h_max) for k in range(n)])
    u_a = torch.from_numpy(u_np).contiguous()
    stage_a = torch.full((n,), W.stage_index(game["stage"]), dtype=torch.long)
    out_a = decode_h1(predictor, win_a, u_a, stage_a)[:, 1, :2].numpy()
    # Independent deployment construction: one deque per stream, populated row by row.
    ids = list(range(n))
    for k, stream_id in enumerate(ids):
        predictor.reset(stream_id)
        for row in win_a[k].numpy():
            predictor.push(stream_id, row.copy())
    out_b = predictor.predict_batch(ids, own.copy(), opp.copy(), game["stage"])
    comparison = technical_parity(out_a, out_b, batch_a=n, batch_b=n)
    historical = json.loads((HERE / "w0_parity_result.json").read_text(encoding="utf-8"))
    result = {
        "schema": "yoshi_present_w0_technical_parity.v1",
        "scope": "supplemental same-batch/same-dtype CPU check; historical 1e-6 gate unchanged",
        "data": {"split": "val", "contains_test": False, "samples": n},
        "checkpoint_sha256": predictor.checkpoint_sha256,
        "comparison": comparison,
        "status": "PASS" if comparison["max_abs"] == 0.0 else "FAIL",
        "historical_gate": {"status": historical["gate"]["status"], "batch_reference": n, "stream_batch": 1,
                            "max_abs": historical["checks"]["stream_reference_max_abs"],
                            "threshold": 1e-6, "source": "w0_parity_result.json"},
        "interpretation": "cross-batch delta alone is not evidence of leakage or instability",
    }
    Path(a.out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
