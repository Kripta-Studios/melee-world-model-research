# Base→Arena contextual macro curriculum

This is separate from `macro_rl`. It learns a contextual choice among complete
Duelist macros (`approach`, nair, up-smash, grab/up-throw, laser, shield and
dash dance), while recovery and macro execution remain the exact Duelist
`Executor`. The prior always chooses the repository's byte-frozen
`DuelistPolicy`; it is not a translated macro approximation.

Training used the local Mac farm with real Faynt Base then Arena. Every
generation evaluated the incumbent and mutations on identical simulator roots
(seed, stage and candidate port). The incumbent was retained unless a mutation
improved lexicographically: wins, stocks taken, then damage dealt minus 0.25×
damage received. The first curriculum used 8 candidates × 4 roots × 3
generations per rival. After its first untouched holdout failed, four additional
Arena generations used 10 candidates × 8 development roots, including
contractions toward the prior and explicit laser-spacing/defense-punish
mutations. The failed holdout was never reused. The final holdout was designated
at seeds 893000–893011 (Base) and 894000–894011 (Arena).

The final holdout uses fresh environment seeds. The decision to continue training
followed inspection of the first holdout. Within each final configuration the
two policies share the stage, port and environment seed. Faynt draws actions
from a batched random stream, so these arms receive different random draws.
The observed differences therefore include opponent sampling variability.

Final simulator results:

| Rival | Arm | W-L | Stocks taken | Damage dealt | Timeouts |
|---|---|---:|---:|---:|---:|
| Base | Duelist prior | 0-12 | 22 | 1644.34 | 0 |
| Base | contextual champion | **2-10** | **26** | 1613.43 | 0 |
| Arena | Duelist prior | 0-12 | **2** | 359.38 | 0 |
| Arena | contextual champion | 0-12 | 0 | **428.81** | 0 |

The Base wins at seeds 893007 and 893008 were real 1–0 stock KOs, not horizon
tiebreaks. Result: **Base gate PASS, Arena gate FAIL**. The adapter is suitable
only for a bounded Base-focused Dolphin smoke; it must not be described as an
Arena improvement.

`verify.py` checks root pairing, development/holdout separation, KO semantics
and exact equality between `champion.npz` and the published result weights.
