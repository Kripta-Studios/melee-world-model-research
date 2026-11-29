# Public bot-vs-bot replays

This directory contains the original Slippi replays produced by our local
Dolphin runs, compressed for publication. It does not contain a game image,
model weights, a Python environment, or human replay data.

## Available bundle

`neutral2_vs_faynt_dolphin4.zip` contains the four original `neutral2` versus
frozen Faynt Arena games from Battlefield/Final Destination × candidate P1/P2.
The archive is 4.12 MB; every uncompressed replay remains byte-identical to the
source whose SHA-256 was recorded before packaging.

`neutral2_vs_phillip_gm_dolphin4.zip` contains the four original `neutral2`
versus Phillip GM games over the same stage/port cells. The candidate won all
four games, with final stock counts 3–0, 3–0, 4–0 and 4–0. The archive is
1.22 MB. BF/P2 is the completed `bf_p2_retry3` run; the earlier attempts did
not produce an eligible completed result.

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

## Final Faynt N32 bundle

Once the final scored campaign manifest accounts for all 32 assigned rows,
create the public bundle with:

```sh
python research/fox_neutral2/replays/package_faynt32.py \
  --campaign-root /home/alvaro/melee-data/neutral2_faynt32_dolphin/campaign \
  --campaign-manifest /home/alvaro/melee-data/neutral2_faynt32_dolphin/campaign/manifest.next.json
```

The packager requires an exhaustive, non-overlapping partition of those rows.
Only complete, eligible replays enter the ZIP; technical failures remain listed
as exclusions with a null score and hashes for any partial replay artifacts.
Before writing, it checks empty player identity fields and recomputes stage,
rules, Game End, frames, stocks, percentages, placement winner and draw-safe
score for every eligible replay. It writes members in a fixed order with fixed
ZIP metadata, records archive/member hashes in this directory's manifest, and
then runs the same portable byte and semantic verification used above.
Re-running it over identical inputs produces an identical ZIP. The public
manifest records the external final campaign manifest's SHA-256 without
publishing its local path.
