# Own Fox BC — first expanded cycle

The first end-to-end Fox controller checkpoint completed 1,000 steps from a
fully random policy. It predicts all physical controller groups: analog
shoulder, C-stick, main stick and buttons. No teacher model or external weights
were loaded. The random-init file only supplied train-only normalization and
stick centres to avoid validation leakage in the stock trainer.

On the expanded 333-game validation cohort, loss fell from 10.6859 at step 0 to
1.6837 at step 1,000. On the fixed 24-game paired view with deployment
conditioning (`rank=UNKNOWN`, `win=None`), loss fell from 10.6825 to 1.6841 and
joint controller accuracy reached 55.82%. Previous-pad persistence remained
stronger overall at 73.76%; on the 42,988 controller-change targets, the learned
policy reached 14.76% joint accuracy versus zero by definition for persistence.

This is useful learning evidence, not a promoted gameplay result. The frozen
protocol specified 128/24, while the authorised active run used all 2,199 train
and 333 validation replays. The deviation was recorded before the first logged
training point in `DEVIATION.md`. Gameplay, CPU latency and search/RL checks are
separate gates.

Sanitized checkpoint: `weights/step1000.pt`  
SHA-256: `899dae3dd353f8091a12c60cd3599d2beebaf66bd787e4633a7f9899ada08b94`

Its tensor state is identical to the local raw run artifact and its CPU logits
are bit-exact on the export probe. The raw file (SHA-256 `c67a2d44…`) remains
ignored because its stock metadata contains private absolute paths.

## Exploratory step-5300 continuation

The separate Mac MPS continuation added 4,300 steps and reduced fixed pilot24
teacher-forced loss to 1.3270. It reset AdamW at LR 1e-4, betas (0.9, 0.95),
weight decay 0.05, cosine-to-0.1 schedule, seed 1. These optimizer details were
not frozen in `SCALE_PROTOCOL.md`, so step5300 is explicitly exploratory. It is
not a replacement for step1000 and remains pending the same-cell game block.
On the exact same 20 pilot24 target batches, joint accuracy improved from
55.82% at step1000 to 63.81%; changed-controller joint accuracy improved from
14.76% to 17.85%. Previous-pad persistence remained higher overall at 73.76%.
