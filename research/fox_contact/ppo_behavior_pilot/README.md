# KL-targeted behavioral PPO pilot

## Controlled behavior change

The parent selector logits were positively scaled by 0.05. This preserves
every initial argmax while reducing the mean dev top-1/top-2 gap from the
unscaled 1.345 to 0.067. Training sampled at temperature 1.5 against the same
reachable pool: own prior, own parent and Base in one third of iterations.

PPO stopped after 15 updates when the fixed 330-state dev panel reached mean
KL 0.01063 (target 0.02) and 20 coupled sampled decisions changed, 6.06% of
the panel. Dev argmax remained unchanged. The coupled comparison uses the same
Gumbel draws before and after, so it measures distribution-driven alternation
rather than independent sampling noise.

## Held-out complete-horizon evaluation

Control and PPO used the same four fresh BF/FD, balanced-port roots per
opponent. Every game was explicitly truncated at 3,600 active frames, delay 0.

| Opponent/mode | Control stocks taken/lost | PPO stocks taken/lost | Control damage dealt/taken | PPO damage dealt/taken |
| --- | ---: | ---: | ---: | ---: |
| Parent, argmax | 0 / 0 | 0 / 0 | 590.70 / 594.00 | 590.70 / 594.00 |
| Parent, sampled | 1 / 1 | 1 / 0 | 319.56 / 523.55 | 290.07 / 365.85 |
| Base, argmax | 0 / 3 | 1 / 3 | 220.27 / 468.86 | 118.85 / 645.19 |
| Base, sampled | 2 / 5 | 2 / 2 | 254.29 / 709.40 | 264.78 / 459.30 |
| Arena, argmax | 0 / 12 | 0 / 13 | 120.81 / 1,164.11 | 127.01 / 1,344.69 |
| Arena, sampled | 0 / 13 | 0 / 11 | 63.65 / 1,195.30 | 30.22 / 1,059.91 |

The intended behavior change is now measurable. Sampled PPO improves survival
against all three opponents and preserves Base stocks, but loses offensive
damage against Parent/Arena. Argmax Base gains one raw stock at a large damage
cost, while argmax Arena is worse and Arena stocks remain zero in both modes.
This is mixed evidence and not a promotion.

No opponent action is a feature or label. `policy.json` exports the independent
actor/critic; `verify.py` pins KL, logit gap, coupled decision change, delay,
truncation and every evaluation panel.
