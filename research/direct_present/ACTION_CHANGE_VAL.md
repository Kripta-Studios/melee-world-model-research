# Focused future-action validation

This is a preregistered, exploratory CPU check of the existing `W0SDirect`
smoke checkpoint. It is independent of the neutral2 result and does not claim
to be E3: closed-loop E3 genuinely depends on the frozen E1 predictor/q inputs
and its prior gates.

The run opened one existing `val` replay through the guarded E1 loader. It did
not open the sealed test split, train a model, run Dolphin, use a GPU, or open a
listener. Player 1 was treated as the future opponent and all of its future
controller inputs were zeroed (`UNK`). The comparison is the model's predicted
future action against persistence of the opponent's current action.

## Frozen protocol and command

The protocol was written before execution in
`action_change_val_prereg.json`. Its SHA-256 is
`b530465789869ac8b5c99c94543c8056459faff16fb01b1481a9b4eff54a12db`.
The frozen analysis script has SHA-256
`e23fc95c6f1de93bf707506c131799f1ecf3b15ee4604fe7c3855bf0ea284e95`.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
taskset -c 28 nice -n 19 \
/home/alvaro/projects/ai/melee-llm/vendor/Faynt-Tournament/.venv/bin/python \
  research/direct_present/action_change_val.py \
  --checkpoint /mnt/d/melee-data/e1_runs_smoke/direct_s0_20261121-150944/ckpt.pt \
  --cache /mnt/d/melee-data/cache/e1_smoke \
  --out research/direct_present/action_change_val_result.json \
  --batch 128 --bootstrap 2000 --seed 20261129
```

The checkpoint was pinned as
`f49ebf6cc19a881fc5c90eb94e9d7b6c4cea84f140a12db04a43f9bd93064675`.

## Result

All 8,770 valid anchors of the validation replay were evaluated. The run took
55.78 seconds at 157.2 anchors/s using one Torch thread. The intervals below
resample 240-frame temporal clusters within this single replay.

| Delay | Model accuracy | Persistence | Difference (pp) | Cluster CI95 (pp) | Accuracy when action changes |
|---:|---:|---:|---:|---:|---:|
| 6 | 29.42% | 54.65% | -25.23 | [-29.89, -20.55] | 19.56% |
| 12 | 25.61% | 37.75% | -12.14 | [-16.08, -8.07] | 16.56% |
| 18 | 22.36% | 26.48% | -4.12 | [-7.46, -0.76] | 14.44% |

Persistence is necessarily zero on the slice defined by a future action change;
the final column therefore reports model accuracy, not a meaningful advantage
over that baseline. Across all frames, the deployment-realistic `UNK` model is
worse than persistence at all three horizons, with all three within-replay
cluster intervals below zero. This is negative evidence against promoting this
particular smoke checkpoint directly into closed-loop delay control.

It does not close the learned-model line: this is one replay and a 300-step
smoke checkpoint, it evaluates the state model's action head rather than a
learned q model, and temporal resampling is not cross-game generalization. A
next action-prediction study should add an explicit transition/marginal floor
and multiple validation games before any sealed-test or gameplay request.

## Evidence

- `action_change_val_result.json` SHA-256:
  `00e88978ccccbea0416c59312c331159af5b3dfb43556f1f7673672c6e2f554e`
- `action_change_val_stdout.txt` SHA-256:
  `54b97c793ccf85537ecc32ae3be1fe7b92771fc11835fac0dfe6dcbe611ded9d`
- Result verification checked `split=val`, 8,770 anchors, horizons 7/13/19,
  one Torch thread, CUDA unavailable, and three upper confidence limits below
  zero.

No artifacts were published.
