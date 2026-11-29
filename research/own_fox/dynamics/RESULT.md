# E1 auxiliary-dynamics BC ablation result

The preregistered expansion gate **did not pass**.  In this deliberately small
offline pilot, adding the action-conditioned dynamics loss made final validation
BC loss 0.3955% worse on average and was worse in all three paired seeds.  This
does not justify expanding E1 on the present evidence and says nothing about
gameplay.

## Exact execution

- CPU only, two threads; PyTorch 2.10.0; no CUDA, RunPod, Dolphin, test,
  holdout, retired-test, or external data.
- E1 cache `e1_v1_trval`, index SHA-256
  `9100d56521b025772fe658bbf3982e58ab223b96d05998dc356948774be17de6`.
- First 8 canonical train games and first 2 canonical validation games, both
  perspectives, stride 4: 38,662 eligible train samples and a fixed first 4,096
  validation samples.  Every sample uses `t,t+1` within one game.
- Seeds 0, 1, 2; 160 optimizer steps per arm; batch 256 sampled with replacement
  (40,960 examples presented per arm); AdamW, LR 3e-4, weight decay 1e-4.
- Shared model: 54 inputs, two 96-wide GELU layers, 18 BC outputs.  Auxiliary
  head: 12 standardized one-step dynamics outputs; weight 0.25.
- Inputs contain only values available at `t`.  Controller and dynamics values
  from `t+1` are labels used only by the two losses.

Each seed used byte-identical shared trunk/BC-head initialization and the same
materialized minibatch tensor for both arms.  Their SHA-256 values are recorded
in `result.json` as `shared_init_sha256` and
`shared_minibatch_indices_sha256`.

## Final fixed-validation metrics

| Seed | BC loss | BC+aux loss | aux − BC | BC analog MSE | aux analog MSE | BC button BCE | aux button BCE | aux dynamics MSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.124814220 | 0.125348046 | +0.000533827 | 0.016834648 | 0.017004622 | 0.107979573 | 0.108343422 | 0.921952188 |
| 1 | 0.130855605 | 0.131384850 | +0.000529245 | 0.017171508 | 0.017194102 | 0.113684095 | 0.114190750 | 0.923124373 |
| 2 | 0.130231276 | 0.130694538 | +0.000463262 | 0.017037025 | 0.017115777 | 0.113194257 | 0.113578759 | 0.920681775 |
| **Mean** | **0.128633700** | **0.129142478** | **+0.000508778** | **0.017014394** | **0.017104834** | **0.111619309** | **0.112037644** | **0.921919445** |

The preregistration required at least 1% mean improvement, improvement in at
least two of three seeds, and no mean component regression.  Observed: -0.3955%
improvement (that is, a 0.3955% worsening), 0/3 improved seeds, and both mean
components worsened.  Therefore `preregistered_expand_rule_passed=false`.

## Artifacts and verification

- `PREREG.md`: SHA-256
  `a5b5c3750448bda518c135007e0e2046388eda2db62b7325e6d26e14e0c9f59f`.
- `run_ablation.py`: SHA-256
  `4c763a43343cd141ea1a0a7ed1c658df3113d6485808c93c82871c8e620db3d3`.
- `result.json` is the machine-readable record, including exact game SHA-1s,
  training curves, initialization/minibatch hashes, and per-seed metrics.

The script passed `py_compile`; a repeated deterministic execution reproduced
all reported loss metrics exactly.  The result artifact contains only canonical
or repository-relative identifiers, not a private user path.
