#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 && $1 =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || exit 2
src="$DWM_RUNS/$1"
dst="$DWM_EXP/$1"
[[ $(realpath -e "$src") == "$src" && $(realpath -e "$dst") == "$(realpath -e "$DWM_EXP")/$1" ]] || exit 3
for f in rows.jsonl manifest.json attempts.jsonl; do
    [[ -f $src/$f && ! -L $src/$f && ! -L $dst/$f ]] || exit 4
    if [[ -e $dst/$f ]]; then
        cmp -s "$src/$f" "$dst/$f" || { echo "conflicting archived $f" >&2; exit 5; }
    fi
done
rsync -a --ignore-existing "$src"/{rows.jsonl,manifest.json,attempts.jsonl} "$dst/"
for f in rows.jsonl manifest.json attempts.jsonl; do cmp -s "$src/$f" "$dst/$f"; done
