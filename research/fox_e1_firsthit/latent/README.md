# Released W1-L first-hit diagnostic

## Exact counterfactual result (v2)

The final v2 natural-history dataset closes the earlier ABI gap: 512 exact
roots have valid 16-frame histories and four same-root branches each. On the
173 informative evaluation roots, BC-prior selection succeeded on 34.68%,
root+action without dynamics on 42.77%, and released W1-L on 36.99%. W1-L was
+2.31 percentage points over the prior (paired 95% bootstrap CI -2.31 to
+6.94), but **-5.78 points versus no dynamics** (CI -10.40 to -1.73).
Therefore the frozen decision is **NO-GO** for a W1-L selection contribution.

Scope is deliberately narrow. These are simulator roots reached by a scripted,
seed-local exploratory approach policy, not roots sampled from human play or a
deployed learned policy. Split independence covers the four fixed fit seeds and
four fixed evaluation seeds only; it does not estimate variation over newly
trained models or new seed cohorts. The reported confidence intervals are a
paired bootstrap over the 173 eligible evaluation roots. They quantify
root-level sampling uncertainty conditional on this checkpoint and these four
evaluation seeds, not between-seed or retraining uncertainty.

Zero-action and deterministic-random-action controls selected 34.68% and
35.84%. Rival controls are causally imputed by persisting the root-time action;
later reactive controls observed in the exact branch are explicitly excluded
from model input. See `COUNTERFACTUAL_PROTOCOL.md`,
`counterfactual_result.json`, `counterfactual_features.npz`, and
`run_counterfactual.py`.

This directory contains an executed CPU diagnostic using the real
`encoder_w1l_source_s0` from release `e1-owned-checkpoints-20261129` (archive
SHA-256 `4dd90b2d06ab43c346111049b9acad93a4b2b22051030913b201b0476045eeff`).
It did not use a newly invented latent model or a pre-existing first-hit head.

On 266 decisive roots from disjoint evaluation games, the constant prior had
AUC 0.500, root+action without dynamics had 0.5656, and released W1-L future
latent had 0.5300. Thus W1-L was **0.0356 AUC below** the capacity-matched
no-dynamics input. Brier was 0.2497 / 0.3263 / 0.3743 respectively. Replacing
the proposed own action by zero or deterministic random controls changed W1-L's
probability by mean absolute 0.0184 and 0.0367, showing that the released model
does respond to its action channel, but this response did not improve factual
first-hit discrimination here.

The result is negative and diagnostic. It cannot decide which candidate would
win an exact branch because replay roots have only one factual future. The
separate exact reactive dataset in `../reactive_dataset.json` has valid branch
labels and native actions but no valid 16-frame pre-root history; joining them
would require inventing history, which this analysis refuses to do.

Artifacts:

- `result.json`: metrics, counts, checkpoint identity and limitations.
- `rows.jsonl`: 1,200 root records and explicit outcomes.
- `features.npz`: W1-L actual/zero/random features, no-dynamics features,
  labels and masks.
- `run.py`: complete loader, split, bridge, latent rollout and head fitting.
- `counterfactual_manifest.json` and `verify_counterfactual.py`: content hashes
  and a lightweight structural/integrity verifier for the exact v2 result.

Reproduce on the local licensed cache (two CPU threads):

```powershell
python research/fox_e1_firsthit/latent/run.py `
  --archive $env:E1_ARCHIVE `
  --cache $env:E1_CACHE `
  --fit-roots 800 --eval-roots 400 --threads 2
python research/fox_e1_firsthit/latent/test_run.py
```

