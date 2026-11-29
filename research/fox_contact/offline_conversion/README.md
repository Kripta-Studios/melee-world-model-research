# Offline conversion ranker

This experiment learns when the frozen `learned_ledge` selector should keep
pressure and when it should retreat under mutual KO threat (opponent at least
70%, own Fox at least 80%). Training
examples come only from our Fox's decisions in complete native-simulator games
against the real Faynt Base checkpoint. Faynt controls are never prediction
targets.

The return is the rank of the terminal tuple `(win, stock margin, stocks taken,
-stocks lost)`. Each game's total weight is bounded, independent of its length.
The gate records impossible/busy states separately and never treats them as a
pressure/retreat decision. Final evaluation uses identical fresh roots,
balanced across ports, and compares the original parent, the corrected-nair
parent, and the learned residual. No Dolphin or cloud is used.

The final comparison must run arms sequentially with the same Faynt seed. A
single batch with arms in different lane indices is exploratory only: the
opponent RNG stream is lane-dependent and is not a paired causal comparison.

Run with the native simulator environment configured:

```bash
python research/fox_contact/offline_conversion/train.py \
  --parent research/fox_contact/macro_curriculum/champion.npz \
  --out research/fox_contact/offline_conversion/final
```

## Executed result (2026-11-29)

Training used 24 complete games on seeds 906000--906007 (pressure,
retreat, and randomized policies). It produced 517 eligible own-policy
decisions: 434 pressure examples and 83 retreat examples. The same-batch
evaluation stored in `final/result.json` is retained as exploratory evidence
only because its arms occupied different Faynt RNG lanes.

The causal comparison in `paired_final/result.json` ran each arm sequentially
on the same eight Battlefield roots (907000--907007), alternating ports, with
Faynt Base seed 940001 reset per arm:

| own policy | wins | terminal stock margin | stocks taken | stocks lost | damage taken |
|---|---:|---:|---:|---:|---:|
| learned_ledge | 2/8 | -11 | 19 | 30 | 3007.37 |
| learned_ledge + fixed nair | 0/8 | -21 | 11 | 32 | 2939.52 |
| offline ranker + fixed nair | 0/8 | -17 | 15 | 32 | 3068.77 |

The learned residual improves the corrected-nair parent by four terminal
stocks, all on port 2; port 1 is unchanged. It does not beat the original
`learned_ledge` parent, which wins twice and leads by six terminal stocks over
the ranker. Therefore this model is **NO-GO for deployment and Dolphin**. It is
a reproducible offline model and a narrow positive signal relative to the
corrected-nair ablation, not a promoted policy.

This gate must not be described as a general high-percent weakness. The three
available real-game replays contain six approximate grounded, close-range
mutual-KO opportunities split 3:3 on which Fox loses the next stock. The
extractor is `research/fox_contact/game/high_percent.py`; geometric opportunity
also does not prove that our Fox is actionable. This experiment tightens that
condition with `actionable` and an idle macro executor, but eight holdout roots
remain too small to establish a port-independent effect.

Artifact hashes:

- parent `champion.npz`: `345060f1e095e746e4756f17e6874e9b514c56f285e6abb5eded38d7345ca956`
- model `final/model.npz`: `3838cbdc253dcdc437809afb402800d2924d1c2e5d7e0a827adefb661c277cf5`
- training/exploratory receipt: `bd1db54ad4bd068359dc88f4d9a23e744897b2459a9cfdf8503d30309dcfa9df`
- paired receipt: `765d81fea027a50ccb1df3734e820cc4b813f94994a788e1386397e0623541e3`
