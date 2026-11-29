# neutral2 vs CPU9 control-positive block

This four-cell local Dolphin block fills opponent coverage for a policy already
shown against Faynt Arena and Phillip GM. Battlefield/Final Destination and
both candidate ports are frozen in `prereg.json`. The policy seeds 42100-42103
come from the `own_fox` league-RL evaluation; they are not the policy seeds of
the earlier `own_fox` Dolphin block (2026112901-2026112904). Consequently this
is comparable coverage by stage and port, not a seed-matched replication.

This is descriptive control-positive evidence, not a rating. Raw execution
stays outside Git. Only validated, identity-sanitized Slippi replays may be
packaged here after play.

## Result

All four cells completed by normal game end: **4-0**, stocks **15-0**. This is
control-positive coverage only. `attempt_audit.json` retains the pre-frame
display failure and the harmless post-game shell-supervisor failure.

The shared verifier needs neither an ISO nor raw execution data:

```bash
python research/fox_chunks/game/verify_public.py \
  --manifest research/fox_neutral2/cpu9_control/replays/manifest.json
```
