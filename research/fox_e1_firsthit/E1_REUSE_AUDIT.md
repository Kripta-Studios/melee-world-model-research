# Historical E1 reuse audit

The inspected public asset is `e1-owned-checkpoints-20261129-v2.zip` from the
[E1 owned-checkpoints release](https://github.com/Kripta-Studios/melee-world-model-research/releases/tag/e1-owned-checkpoints-20261129),
SHA-256 `4dd90b2d06ab43c346111049b9acad93a4b2b22051030913b201b0476045eeff`.
Its manifest contains 14 models: two owned source encoders and twelve BC
transfer/scratch checkpoints. There is no calibrated first-hit head.

The genuine W1-L source encoder is usable only through its E1 ABI: 16-frame
history, `enc_kind=prereg`, `d=128`, learned action embedding, and dynamics
targets at offsets 1..32. Its own config explicitly says it has no event/value
heads, only a decoder of future fields over `sg(z)`. The own-Fox simulator
checkpoint instead exposes the `meleebot.rl.Actor` causal ring and four
autoregressive controller heads. Therefore their state dictionaries and input
ABIs are not interchangeable, and attaching W1-L directly inside the executed
own-Fox brancher would be false reuse.

The confirmatory model in `result.json` is consequently a 24-feature logistic
root/action predictor without dynamics. Its result is not attributable to E1.
A separate completed lane under `latent/` evaluates the real released W1-L
representation on compatible cached histories. It underperforms its
capacity-matched no-dynamics comparator by 0.0356 evaluation AUC. Because these
are factual replay roots, not paired counterfactual branches, the lane is a
retrospective representation diagnostic under its stated causal limits.
