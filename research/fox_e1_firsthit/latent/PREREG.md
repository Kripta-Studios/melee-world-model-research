# Predeclared retrospective E1 diagnostic

The fixed constants in `run.py` choose disjoint games by SHA-256 with fit seed
`7126112901` and evaluation seed `7226112901`, before reading any outcome. Roots
are selected only from current-state distance (2--42 units), live stocks and
finite coordinates. The observation is the 16 real frames ending at the root.

The proposed own T=1 controller is the controller observed at the root, repeated
for W1-L's next four-frame block. The rival controller is causal persistence of
its root controller. W1-L receives neither future state nor future controls.
Replay future is consulted only afterwards to label the first percent/stock
event inside 90 frames.

This is Plan B and not a counterfactual selector: each replay root has only its
factual outcome. Zero/random actions test model sensitivity and do not acquire a
causal branch label. The comparison uses the same fit/eval rows and identical
256-input logistic heads for released W1-L dynamics and root+action without
dynamics. A constant fit-rate prior is the trivial baseline.

