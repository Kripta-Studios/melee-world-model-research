#!/usr/bin/env bash
# T-01: compila la librería optimizada de melee-brute en el checkout MELEE_SIM (train/farm/common.py:24-32).
# No necesita la ISO: la extracción de data/ es un paso aparte (make extract ISO=...).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$HOME/projects/ai/melee-brute"
git rev-parse HEAD
# El Makefile usa .venv/bin/python para generar cabeceras (como hace `make bootstrap`, sin la extracción)
uv sync --dev --python 3.12
time make -j"$(nproc)" python-release
ls -la build/melee_core/python-release/libmelee_core.so
sha256sum build/melee_core/python-release/libmelee_core.so
