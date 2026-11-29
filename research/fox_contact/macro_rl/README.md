# Macro RL from the winning Duelist

This lane abandons token-level BC decoding. The action space is made of full
Duelist macros: approach/spacing, short-hop nair, shield-grab, up-throw/up-air,
punish up-smash, laser and recovery. CEM learns seven causal scheduling
regions; macro execution and the out-of-contact/recovery scheduler remain
shared. The frozen source is Duelist v1 (`125c7e…90d9`), whose development
game beat CPU9 on Battlefield.

Training ran locally on the Apple Silicon Mac against the real
Faynt-10M-Arena farm brain: population 6, two full-stock episodes per member,
two generations, Battlefield and Final Destination. The objective was
`damage dealt + 140 × stocks taken − .25 × damage taken − 45 × stocks lost`.
Generation-best return improved from -446.49 to -349.07. No cloud was used.

The final comparison uses fresh seeds and the exact frozen Duelist v1, not the
central parameter vector:

`frozen v1` directly instantiates the repository's `DuelistPolicy` and its
`Executor`. The farm rebuilds a libmelee `GameState` with `StateBuilder` and
applies that same executor through `SimController`; therefore the scheduler and
macro code are the Dolphin code, while only the environment/controller
transport is the simulator translation. It is not a reimplemented macro table.

| Rival | Arm | W-L | Damage dealt | Stocks taken | Objective |
|---|---|---:|---:|---:|---:|
| Arena | frozen v1 | 0-4 | 191.34 | 1 | -751.51 |
| Arena | learned | 0-4 | 94.54 | 0 | -1016.13 |
| Base | frozen v1 | 1-3 | 792.96 | 11 | 1290.67 |
| Base | learned | 1-3 | 589.03 | 6 | 406.04 |

Every final episode reached a stock-defined terminal result. The learned
scheduler lost on both primary offensive measures—positive damage and stocks
taken—against both the selection rival and the transfer rival. Verdict:
**NO-GO**; do not promote the learned adapter to Dolphin. `arena_adapter.py`
is retained as an auditable delivery path, not as a promoted entrant.

The Base wins were genuine KOs, not horizon tiebreaks: frozen seed 795906 and
learned seed 795907 each ended 1–0 stocks with `timeout=false`. The four seeds
per arm were 795900/2/4/6 for frozen and 795901/3/5/7 for learned; Arena used
the analogous 794900–794907 split. Thus this first block balanced stages and
ports but did **not** share identical simulator roots across arms. The later
`macro_curriculum` experiment corrects this with duplicated roots per arm.

`backend_benchmark.json` records the requested local check: on WSL the same
323-frame Base workload took 120.07 s on CUDA versus 143.74 s on CPU, including
load/capture, so CUDA was the faster WSL backend. The requested Arena campaign
itself ran on Mac CPU through the portable Faynt backend.

Run `python verify.py` for the dependency-free result audit and
`pytest test_macro_policy.py` for the scheduler ABI tests.
