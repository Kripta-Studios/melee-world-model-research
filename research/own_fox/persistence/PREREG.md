# Causal persistence adapter: frozen protocol

Frozen before the first validation run on 2026-11-29.

## Data boundary

The adapter threshold is selected only from perspectives whose `games.npz`
`val` flag is zero. Validation is never used for fitting, threshold selection,
feature selection, or retries. The sole reported validation run uses the fixed
pilot24 view, seeds 0..19, batch 32 and context 256, exactly as the BC1000
offline report. Test/holdout replays are forbidden.

## Frozen decision rule

For history through frame `t`, let `a0` be the physical controller already sent
at `t`. The frozen BC1000 checkpoint is run autoregressively (no teacher forcing)
to obtain greedy complete-controller candidate `a1`. The four heads are scored
along their own causal paths:

`score = log p_BC(a1 | history) - log p_BC(a0 | history)`.

The adapter emits `a1` iff `a1 != a0` and `score >= tau`; otherwise it emits
`a0`. Thus persistence is the explicit hurdle and the BC checkpoint supplies
the distribution of a new controller. Inputs contain no frame-`t+1` field.

`tau` is selected by exact train-only empirical risk minimisation over 24 fixed
train batches (RNG seeds 1000..1023): maximize complete-controller accuracy;
ties choose the larger threshold (fewer transitions). The candidate model and
all other formula details are fixed. No validation retry or post-validation
change is allowed.

## Report

On identical samples report complete-controller accuracy for persistence,
causal greedy BC, the historical teacher-forced BC comparator, and the adapter;
changed-target accuracy, predicted transition rate, correct transition count,
head accuracies, sample hashes, sizes, CPU latency, and deployability. Export
the small JSON adapter only if its validation joint accuracy strictly exceeds
persistence. The base checkpoint remains unchanged.

