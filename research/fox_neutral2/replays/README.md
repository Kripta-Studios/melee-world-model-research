# Public bot-vs-bot replays

This directory contains the original Slippi replays produced by our local
Dolphin runs, compressed for publication. It does not contain a game image,
model weights, a Python environment, or human replay data.

## Available bundle

`neutral2_vs_faynt_dolphin4.zip` contains the four original `neutral2` versus
frozen Faynt Arena games from Battlefield/Final Destination × candidate P1/P2.
The archive is 4.12 MB; every uncompressed replay remains byte-identical to the
source whose SHA-256 was recorded before packaging.

[`manifest.json`](manifest.json) maps every archive member to its stage, ports,
end condition, final stocks, frame count, source data hashes, original replay
hash and privacy audit. The replays are bot versus bot. Slippi metadata has no
name tag, netplay name, connect code, SUID or other third-party player
identifier on either port.

## Verification

Hash and archive verification uses only Python's standard library:

```sh
python research/fox_neutral2/replays/verify.py
```

Full replay verification additionally parses every Slippi file and recomputes
stage, rules, Game End, frames, stocks, winner and empty identity fields:

```sh
python -m pip install peppi-py
python research/fox_neutral2/replays/verify.py --semantic
```

The second command extracts members only into an automatically removed system
temporary directory. No source replay path is required.

The later `neutral2` versus Phillip GM block is intentionally absent until its
four games finish and pass the same replay-derived checks.
