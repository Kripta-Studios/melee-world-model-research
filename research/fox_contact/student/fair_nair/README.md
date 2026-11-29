# Fair/nair entry selector

Small native-simulator experiment against Faynt 10M-Base. Each natural
range-entry root is reproduced from spawn twice, once per aerial. The complete
pre-root structured state and both controller inputs must hash identically.
This avoids the false claim that simulator rollback also snapshots Faynt's
external recurrent cache and RNG.

Four fixed seeds train a one-split decision stump from branch return; four
disjoint fixed seeds are a root-level holdout. The return is damage dealt minus
1.25× damage taken plus stock terms over 120 frames. Holdout is never used to
choose the split. This is a small development experiment, not an independent
game-strength test.

The experiment changes only fair-versus-nair selection. Duelist's fixed nair
executor correction remains a separate frozen intervention.
