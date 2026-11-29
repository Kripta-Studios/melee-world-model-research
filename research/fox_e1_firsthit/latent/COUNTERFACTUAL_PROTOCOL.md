# Frozen W1-L counterfactual evaluation protocol

This protocol was written after the v2 branch dataset existed but before W1-L
features, heads, or metrics were computed. Dataset generation and its outcome
counts were already visible; no W1-L result was available.

- Input cohort: all 512 roots and four candidates in `../v2`, with fit and
  evaluation seeds fixed by `v2/protocol.json`. No root or seed crosses splits.
- Bridge: exact native state fields become E1's 33 float32 columns. Native
  controller button masks become the eight physical bits; sticks stay on the
  -80..80 grid; native 0..255 triggers are rounded to E1's 0..140 range.
- W1-L ABI: 16 observed frames make four latent blocks. Action conditioning is
  `[B,4,4,2,15]`: observed history controls at rows 4:16 supply the first three
  transition blocks; the candidate's four-frame own plan supplies the fourth.
  The rival is causally imputed by persisting its frame-one root action across
  that block; later branch-reactive rival controls are never read. Visibility
  is one. No branch endpoint or future control is an input.
- Fit labels: only `own_first`/`received_first`; ties and no-event stay explicit
  and are excluded from the binary head. One regularized logistic head is fit
  for each representation on fit seeds only.
- Arms on identical roots/candidates: BC log-probability prior; E1 root latent
  plus raw candidate action without dynamics; E1 root plus released W1-L future
  latent; and zero/random own-action perturbations scored by the learned W1-L
  head. Random controls are deterministically derived from root/candidate IDs.
- Primary metric: evaluation-root selection success. A selected `own_first` is
  one; `received_first`, tie, and no-event are zero. Only roots containing at
  least one decisive candidate are eligible. Secondary metrics are decisive
  candidate AUC/Brier and paired root bootstrap deltas (10,000 resamples, seed
  20261129). No checkpoint or threshold is selected from evaluation metrics.

