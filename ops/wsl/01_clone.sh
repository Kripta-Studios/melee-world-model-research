#!/usr/bin/env bash
# T-01: clona melee-llm en el SHA fijado (RES-8) en ~/projects/ai/melee-llm.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
MELEE_LLM_SHA="${MELEE_LLM_SHA:-ef8ff4ac180722a63bc623c90b3e0f57395bb0d6}"
mkdir -p "$HOME/projects/ai"
cd "$HOME/projects/ai"
if [ ! -d melee-llm/.git ]; then
  git clone https://github.com/mateo19182/melee-llm melee-llm
fi
cd melee-llm
git fetch origin
git checkout --detach "$MELEE_LLM_SHA"
git rev-parse HEAD
uv --version
