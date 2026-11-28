#!/usr/bin/env bash
# melee-brute tests/test_data.py busca ./SSBM.iso. Se enlaza (no se copia) la ISO del usuario, se ejecuta y se retira.
set -uo pipefail
ISO="$1"
cd "$HOME/projects/ai/melee-brute"
ln -sfn "$ISO" SSBM.iso
MSL_DATA_DIR="$HOME/melee-data/msl-data" .venv/bin/python -m pytest -q -ra -p no:cacheprovider tests/test_data.py 2>&1 | tail -5
rm -f SSBM.iso
