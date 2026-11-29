# Hitlag defense opportunity probe

This is a pre-training, exact-simulator screen for an orthogonal defensive
control opportunity. It does not assume that the baseline stick is neutral.
The `control` arm preserves the frozen OWN-Fox decoder output exactly.

Five fixed alternatives replace only main-stick angle during the last two
frames of a verified received-damage hitlag period: stage-in, up, down,
knockback-perpendicular biased toward stage, and with-knockback. Eligibility
requires an observed percent increase, unchanged stocks and positive hitlag.
Buttons, c-stick, triggers and every noneligible frame remain identical.

The single planned cohort uses four fresh seeds, both candidate sides,
alternating Battlefield/Final Destination and frozen Faynt-10M-Base. Each arm
restarts the same candidate and rival RNG seeds. Primary deltas are restricted
to lane pairs where both control and intervention have eligible support.
`protocol.json` fixes the opportunity gate before reading results.

Run locally with the compiled `melee-brute` backend and the frozen
`research/own_fox/train/weights/step25300.pt` checkpoint:

```text
python opportunity.py --runtime <faynt-runtime> --brute <melee-brute> \
  --checkpoint research/own_fox/train/weights/step25300.pt \
  --out research/fox_contact/hitlag_defense/result.json \
  --seeds 4 --seed-base 764200 --max-frame 1200
```

No model is trained unless a fixed angle first passes the declared return,
damage/stock-loss, safety and common-support thresholds. This directory never
stores rival weights, private runtime paths or opponent controller labels.

The single local cohort was stopped after 2,827 seconds to satisfy the project
close request. It had not written its atomic result, so no partial arm metrics
are claimed and the opportunity remains unconfirmed. See `interrupted.json`.
