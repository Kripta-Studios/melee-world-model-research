#!/usr/bin/env bash
# T-01: clona melee-brute (checkout MELEE_SIM), slippi-ai y Faynt-Tournament en los SHAs que usa melee-llm ef8ff4ac.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
BRUTE_SHA="${BRUTE_SHA:-090e54b048b7d51e82f9f6b551046c2ca8b130c7}"   # tool.uv.sources de melee-llm/pyproject.toml
SLIPPI_SHA="${SLIPPI_SHA:-5ada33e90c6c87fe83a1fb2d1a8105a96fd7b05b}" # docs/bots.md:45
FAYNT_T_SHA="${FAYNT_T_SHA:-d20961761814caf01f5db19c945d00ab757730ea}" # docs/bots.md:45 (d209617)

clone_at () { # url dir sha
  if [ ! -d "$2/.git" ]; then git clone "$1" "$2"; fi
  git -C "$2" fetch origin
  git -C "$2" checkout --detach "$3"
  echo "$2 $(git -C "$2" rev-parse HEAD)"
}

cd "$HOME/projects/ai"
clone_at https://github.com/mateo19182/melee-brute melee-brute "$BRUTE_SHA"
mkdir -p melee-llm/vendor
cd melee-llm/vendor
clone_at https://github.com/vladfi1/slippi-ai slippi-ai "$SLIPPI_SHA"
clone_at https://github.com/Na00s/Faynt-Tournament Faynt-Tournament "$FAYNT_T_SHA"
