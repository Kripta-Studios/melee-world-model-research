# Dolphin adapter preflight for `neutral2`

Date: 2026-11-28. Scope: interface and parity only. No Dolphin process, ISO,
WSL, game, cloud service or publication was used.

## Adapter

[`install_faynt_dolphin_neutral2.py`](../../ops/mac/install_faynt_dolphin_neutral2.py)
patches only a disposable pinned `melee-llm` checkout. It refuses source drift
using the audited upstream hashes for `melee_llm/bots/__init__.py` and
`melee_llm/bots/bot_faynt.py`. The confirmation runtime is not a target and was
not edited.

The wrapper keeps the real Faynt call to `model.step` unchanged, including its
temperature-1 generator. Its returned packed controller is proposal A. It then
reuses the candidate implementation in
[`faynt_neutral2_override.py`](../../ops/mac/faynt_neutral2_override.py) to
decode proposal B from `out.hidden_states`, score both proposals and select.
Selection occurs before `controller_of` and before the physical controller API
calls. Therefore ineligible frames return proposal A byte-for-byte at the
packed-controller boundary; the added greedy head consumes no RNG and does not
advance the backbone or cache.

The entrant form is:

```text
faynt:10M-Arena,neutral2=1,device=cpu,threads=4,seed=<fixed>,metrics=<path>/FOX
```

The selector path is frozen into the installed wrapper by the hash-gated
installer; an evaluator should not add a second path through the entrant spec.

## Real-wrapper, real-weight proof on Mac CPU

The test used a fresh temporary tree produced from pinned `melee-llm` commit
`ef8ff4ac180722a63bc623c90b3e0f57395bb0d6`. It installed the adapter with the
hash gate active, loaded upstream and adapted `bot_faynt.py` as separate modules,
and loaded the real Arena checkpoint into both on CPU. The confirmation checkout
and its private `neutral2_runtime` were only read.

[`faynt_dolphin_parity_probe.py`](../../ops/mac/faynt_dolphin_parity_probe.py)
fed both wrappers the same five parsed states, covering every ineligibility
predicate: airborne, outside center, percent at 100, own player below the floor,
and rival below the floor. Both wrappers used seed `20261128` and temperature
1.0. For each state the probe compared all 11 physical controller calls (main
stick, C-stick, shoulder and eight buttons). It also compared the final Torch
generator state.

Result: exact applied-input parity on 5/5 frames, 11/11 controller events per
frame, and exact final RNG-state parity. The adapted wrapper exercised the real
greedy-head and confidence-scoring interface on every frame but selected zero
times because all five states were deliberately ineligible. The machine-readable
record is [`dolphin_adapter_parity.json`](dolphin_adapter_parity.json).

The same probe then exercised a positive causal path on a grounded, central,
30%-damage state. It searched controlled CPU generators from seed 0 and stopped
at the first valid intervention, seed 8 (9 attempts). The temperature-1 sample
had main-stick X `0.3562499881`; the greedy proposal had X `0.5`. Their joint
log probabilities were `-5.6836743` and `-0.1423847`, respectively, a real
advantage of `5.5412896` nats, above the frozen 2-nat margin. A separately
loaded copy of the farm selector returned exactly the adapter's selected packed
controller. The wrapper then applied that selected controller exactly through
all 11 physical controller calls. Thus the probe covers both abstention parity
and one effective positive intervention with the real weights and interfaces.

The JSON pins the upstream wrapper, selector, checkpoint and config hashes. It
also records the generated adapted-wrapper hash for this exact temporary path;
because the installer embeds the selected absolute selector path, a fresh
evaluation installation records a different adapted-wrapper hash and must not
pretend it is byte-identical.

This proof establishes that the adapter can load the real model and preserves
the temperature-1 controller and RNG outside eligibility. It does not establish
strength, transfer to Dolphin, timing under Dolphin, or a classification result.

## Pending local game proof and official classification

A bounded local Dolphin game can be run in the existing environment when it is
available, as was already done for `risk1`. That local operator may use the
already approved local ISO path; it does not need an independent evaluator or a
second ISO. Before launch it should install the hash-gated adapter into a fresh
evaluation checkout, verify the upstream, selector and checkpoint hashes, and
record the newly generated wrapper hash. Raw replay, result and telemetry should
remain separate from this no-game preflight.

Only official registration/rating remains dependent on the external operator
and its classification protocol. This task deliberately ran no additional local
game, and the existing simulator or interface evidence must not be presented as
an official Dolphin rating.
