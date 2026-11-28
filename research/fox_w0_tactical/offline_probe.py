"""CPU-only feasibility probe for a future Fox tactical action selector.

The observed own F+1 controller and a neutral stress alternative are compared
under persistent and neutral opponent-control hypotheses.  The safety score is
explicitly diagnostic, not a learned value and not an admission signal.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E1 = ROOT / "pilot" / "e1"
YP = ROOT / "research" / "yoshi_present"
for path in (HERE, ROOT, E1, YP):
    sys.path.insert(0, str(path))

import gate as G
import w0_adapter as W
from w0_parity import decode_h1


def safety_proxy(rows, E):
    """Transparent one-frame survival proxy; never represented as learned value."""
    me = rows[:, 0]
    offstage = np.maximum(np.abs(me[:, 0]) - 70.0, 0.0) + np.maximum(-me[:, 1], 0.0)
    return 1000.0 * me[:, E.I_STK] - me[:, 7] - 2.0 * me[:, 11] - 0.5 * offstage


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default=str(HERE / "result.json"))
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--latency-reps", type=int, default=100)
    a = p.parse_args()

    import torch
    import data as DT
    import e1common as E

    torch.set_num_threads(2)
    if torch.cuda.is_available():
        raise RuntimeError("probe must run with CUDA_VISIBLE_DEVICES='' on CPU")
    predictor = W.DirectH1Predictor(a.checkpoint, Path(a.cache) / "vocab.json", threads=2)
    arrs, games = DT.load_cache(a.cache, splits=("val",), max_games={"val": 1},
                                context="Fox W0 tactical admission probe")
    block = DT.Block(arrs, games, device="cpu")
    game = block.games[0]
    candidates = np.arange(predictor.hist - 1, game["n"] - 1, dtype=np.int64)
    n = min(a.samples, len(candidates))
    f = candidates[np.linspace(0, len(candidates) - 1, n, dtype=np.int64)]
    idx = torch.as_tensor(game["lstart"] + f)
    win = DT.gather(block.R, idx, -(predictor.hist - 1), 1).contiguous()
    proposal = block.R[idx + 1, 0, E.CTRL0:E.CTRL0 + E.N_CTRL].numpy().copy()
    alternative = np.zeros_like(proposal)  # raw neutral: no bits, centered stick cells, no triggers
    rival_persist = block.R[idx, 1, E.CTRL0:E.CTRL0 + E.N_CTRL].numpy().copy()
    rival_neutral = np.zeros_like(rival_persist)
    stage = torch.full((n,), W.stage_index(game["stage"]), dtype=torch.long)

    def predict(own, rival):
        u = torch.from_numpy(np.stack([W.causal_h1_controls(own[k], rival[k], predictor.model.h_max)
                                       for k in range(n)]))
        return decode_h1(predictor, win, u, stage).float().numpy()

    rows = {(own_name, rival_name): predict(own, rival)
            for own_name, own in (("proposal_observed", proposal), ("neutral_stress", alternative))
            for rival_name, rival in (("rival_persist", rival_persist), ("rival_neutral", rival_neutral))}
    score = {key: safety_proxy(value, E) for key, value in rows.items()}
    margin_persist = score["proposal_observed", "rival_persist"] - score["neutral_stress", "rival_persist"]
    margin_neutral = score["proposal_observed", "rival_neutral"] - score["neutral_stress", "rival_neutral"]
    sign_disagreement = np.sign(margin_persist) != np.sign(margin_neutral)
    own_state_delta = np.linalg.norm(rows["proposal_observed", "rival_persist"][:, 0, :2]
                                     - rows["neutral_stress", "rival_persist"][:, 0, :2], axis=1)

    one_win = win[:1]
    one_stage = stage[:1]
    one_u = torch.from_numpy(W.causal_h1_controls(proposal[0], rival_persist[0], predictor.model.h_max))[None]
    for _ in range(10):
        decode_h1(predictor, one_win, one_u, one_stage)
    samples = []
    for _ in range(a.latency_reps):
        t0 = time.perf_counter_ns()
        decode_h1(predictor, one_win, one_u, one_stage)
        samples.append((time.perf_counter_ns() - t0) / 1e6)
    q = np.quantile(samples, [0.5, 0.95, 0.99])

    evidence = {"value_checkpoint": None, "value_calibrated": False, "causal_model": True,
                "alternative_defined": False,  # real Faynt greedy alternative is not wired in this probe
                "reliability_defined": False,  # no calibrated uncertainty/error bound for action ranking
                "latency_p99_ms": float(q[2]), "latency_budget_ms": 4.0}
    result = {
        "schema": "fox_w0_tactical_admission.v1",
        "scope": "offline CPU val-only feasibility; no simulator, no game, no independent test",
        "checkpoint": predictor.metadata(),
        "data": {"split": "val", "contains_test": False, "games": 1, "samples": n},
        "stress_probe": {
            "proposal": "observed own u(F+1), used only as a causal stand-in for a policy proposal",
            "alternative": "neutral raw controller; not the final learned Faynt alternative",
            "opponent_hypotheses": ["persist u_opp(F)", "neutral"],
            "diagnostic_proxy": "1000*stocks - percent - 2*hitstun_left - 0.5*offstage_excess",
            "proxy_is_learned_value": False,
            "rank_sign_disagreement_fraction": float(sign_disagreement.mean()),
            "robust_nonzero_margin_fraction": float(((margin_persist * margin_neutral) > 0).mean()),
            "mean_predicted_self_xy_change_between_own_controls": float(own_state_delta.mean()),
            "p95_predicted_self_xy_change_between_own_controls": float(np.quantile(own_state_delta, .95)),
        },
        "latency_cpu_batch1_ms": {"reps": a.latency_reps, "p50": float(q[0]), "p95": float(q[1]),
                                  "p99": float(q[2]), "threads": 2},
        "inventory": {"local_vhat_checkpoints": 0,
                      "faynt_hook": "modify proposal before queue/press; tactical option must be explicit",
                      "final_alternative": "greedy Faynt decode from the same hidden state (not yet wired)"},
        "admission_evidence": evidence,
        "gate": G.admit(evidence),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["gate"]["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
