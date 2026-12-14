#!/usr/bin/env bash
set -euo pipefail
# The Python entry point pairs each profile exclusively with its own smoke run.
exec "$PY" -m dwm.farm.profile "$@"
