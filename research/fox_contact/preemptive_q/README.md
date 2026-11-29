# Causal pre-contact selector against Arena

The motivating two V1/Arena Battlefield replays had shine as 7/8 first injuries per stock at 4.6–15.1
units. That was not treated as a general classifier rate: a separate eight-game audit found only 3/51
18-unit alerts preceding shine for another Arena policy, and the Base audit found 3/424. The trigger is
therefore policy- and rival-dependent.

`train.py` compares six physical responses in native Arena rollouts on matched seeds, stages and sides:
preserve backbone, short shield, jump-retreat, retreat, preemptive shine, and grab. The final gate chooses at
the preceding grounded locomotion decision (own action 14–23, gap 15–28, closing rival), before the <=18
contact crossing. Airborne states and all frames outside the window retain the OWN-Fox backbone exactly.
Features use only present/past public position, velocity, facing, geometry and own state. Rival action IDs,
controller rows, hidden state and the eventual hit are not features or labels.

Training covered seeds 98600–98609. Across fixed response arms it found only 35 actionable opportunities and
zero measured 45-frame interruptions, so the fitted Q surface is weak. The untouched evaluation used seeds
98900–98903, both ports and alternating Battlefield/Final Destination:

- selector: 4 opportunities, 0 interruptions, 4 own openings, 33.59 damage dealt, 1,589.83 taken, 7 stocks remaining;
- backbone control: 5 opportunities, 0 interruptions, 1 own opening, 10 damage dealt, 1,494.21 taken, 4 stocks remaining.

Although the selector created three more openings and retained three more aggregate stocks, it did not meet
minimum coverage (10) or improve interruption rate, and it took 95.62 more damage. Decision: **NO-GO**. It is
not a global shield rule and is not approved for Dolphin/Arena deployment.

As descriptive transfer evidence only, the last stock of the best selector versus Base also began with an
opponent shine at frame 6829 (preceding action-state IDs 180 and 39), followed within 198 frames by bair +15, nair +12 and
smash +15. This supports the shared failure motif, not transfer of the learned gate: the broader Base alert
audit had zero coverage of its three first shines.
