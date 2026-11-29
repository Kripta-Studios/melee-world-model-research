# Automatic reachable-frontier curriculum against Arena

This experiment replaces the scarce high-percent edge target with measured,
reachable per-game steps. It does not claim the final state is impossible.

The frozen ladder is: close opponent at 5%, close at 20%, at least 25% near
the ±30 edge band, at least 45% near ±40, then an opponent stock loss. Per
game, the runner records maximum opponent percent at close/edge bands, maximum
edge position while close, damage dealt/taken and stocks. No opponent action
is stored or used as a learning label.

The initial policy covered close-5 in 2/4 development games but close-20 in
0/4, so the automatic target began at close-20. Three accepted generations
then advanced the optimization target through close-20, edge30/25 and
edge40/45 using frontier coverage followed by dense potential return.

On eight full-game holdout seeds never used for selection:

- prior: close-5 6/8, close-20 2/8, edge30/25 1/8, edge40/45 0/8, stocks 0;
- champion: close-5 5/8, close-20 4/8, edge30/25 1/8, edge40/45 0/8, one raw
  opponent stock loss that did not traverse the high-edge ladder;
- damage dealt rose from 120.21 to 142.51, while damage received also rose
  from 2,129.42 to 2,497.40.

This is early-frontier progress, not Arena promotion. The champion doubles
fresh close-20 coverage and increases damage, but does not improve edge30/25,
never reaches edge40/45, and pays substantially more incoming damage. The one
raw stock loss does not count as completing skipped ladder stages; its
attribution is not hit-confirmed and may include a trajectory-induced
self-destruct.

`report.json` contains per-game distribution summaries, `policy.json` exports
the learned contextual macro weights, and `verify.py` pins seeds, progression,
identities and the no-opponent-label contract.
