# E1 first-hit causal selection preregistration

This file and `prereg.json` were written before generating or inspecting any
first-hit branch labels. Every candidate at a root starts from the same native
simulator checkpoint and sees the same opponent continuation. The fit and
evaluation seeds are disjoint. Simultaneous hits and censored/no-event branches
remain explicit categories and cannot silently become negative labels.

The primary question is selection, not ordinary classification: on a new root,
does the fitted no-dynamics score choose an alternative that lands the first
hit more often than the frozen BC prior and a fixed hand heuristic? The exact
branch label is an offline interventional oracle only. Dolphin is gated on both
paired confidence intervals being strictly above zero.

Historical E1 reuse is conditional on finding a compatible calibrated
first-hit head. Existing E1 assets may still initialize representations only
if their causal ABI matches; an unrelated V-hat or BC objective will not be
presented as a first-hit model.
