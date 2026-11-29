# Causal decoding for the own Fox

This lane changes no weights. It compares three causal decoders for the own
`step25300` checkpoint against an active, reactive copy of the same checkpoint:

* `baseline`: upstream autoregressive sampling at temperature 1;
* `top_p`: temperature 0.85 and nucleus 0.92 at each autoregressive head;
* `change_ranked`: four complete autoregressive samples. Proposal zero is the
  matched upstream sample; another proposal is used only when joint model
  log-probability plus 0.35 per changed head clears it by at least 0.5.
* `contact_buffer`: eight samples; it ranks approach direction while far and
  alternates attack-pressed/attack-released candidates while close.

The paired Mac run used six fresh simulator seeds, Battlefield/Final
Destination, both candidate sides and 900 frames. The rival sampled actively
and reacted to every changed trajectory. Stock margin alone initially made
`change_ranked` look favourable (7/2/3 cells; mean paired delta +0.583), but the
contact instrumentation rejects that interpretation. It dealt positive damage
in **0/12** cells and recorded no first hit, versus 6/12 contact cells and six
candidate-first hits for baseline. Its apparent stock result came from opponent
auto-KOs (16 versus 8). `top_p` contacted in only 3/12 cells. Therefore neither
candidate is promoted to Dolphin. Wins/draws/losses were 7/3/2 baseline, 5/6/1
top-p, and 7/4/1 change-ranked; these outcomes are reported but not treated as
strength when contact collapsed.

One follow-up attempted to repair contact directly. `contact_buffer` also made
contact in 0/12 cells, never landed first, collapsed to zero controller
transitions, and lost 6/12. This second failure closes the decoding lane: the
baseline remains the only arm with meaningful candidate-originated contact.

`dolphin_adapter.py::DolphinDecodingPolicy` is the delivery adapter. It reuses
the upstream raw-Slippi encoder and causal RoPE cache, and replaces only the
four-head decode. The evidence JSON is `result.json` (SHA-256
`40084388a75ab0fa1a5e16d6cb1bdc9bc8b106e9c66826206b73d636c3b9b9e2`).

Run unit tests with `python test_decoder.py -v`. Re-run the simulator on a Mac
with the pinned melee-llm environment and extracted melee-sim-light data:

```bash
python run_sim.py --checkpoint step25300.pt --source-root melee-llm/train \
  --out result.json --max-frame 900 --threads 2
```

Limits: simulator only, 12 paired cells, same checkpoint on both sides, no
uncertainty interval, and no claim that the candidate transfers to Dolphin.
