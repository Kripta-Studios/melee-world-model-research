# Learned-ledge Base refinement

This line freezes `champion.npz` and `LedgeContextPolicy` as the exact parent. A residual may change only a
bounded late-stock decision; every other frame, including recovery and ledge get-up, falls back to the parent.
Faynt-10M-Base is the real released model in the native simulator. Candidates are run sequentially with the
same Faynt seed, stage, environment seed and balanced candidate ports. Before the first residual action, all
234 candidate development/holdout prefixes matched the corresponding parent prefix.

Three increasingly specific hypotheses were evaluated:

| Round | Full games | Dev-selected residual | Fresh holdout versus parent | Decision |
|---|---:|---|---|---|
| late-stock spacing | 154 | shield/laser spacing, stocks≤2, percent≥70 | both 0 wins, stock margin −28; residual last-two-stock damage margin −1006.28 vs −840.89 | reject |
| preemptive nair abstention | 80 | shield/dash instead of unconfirmed nair | both 2 wins; residual margin −17 vs parent −16 and took 147.79 more damage | reject |
| causal post-miss guard | 80 | dash 30 frames after a damage-free nair start | both 2 wins and margin −19; residual last-two-stock margin −1007.02 vs −965.77 | reject |

The rounds used disjoint seeds 900000–905011, alternating ports on Battlefield. All 314 games reached a real
stock terminal—none ended with both players alive—and required 1,563.41 seconds on the local Mac CPU backend.
Selection ranked wins, terminal stock margin, late-stock damage margin, then total damage return. The pilot's
pre-action stock counter omitted the final loss, so its receipt is retained as exploratory; rounds two and
three use the corrected terminal stocks and explicit timeout tiebreak.

No residual won its untouched comparison. The parent remains the promoted model; no Dolphin game was launched
for these regressions. `verify_refine_base.py` checks hashes, root separation, prefix identity, full-game
terminals and the no-promotion decision.
