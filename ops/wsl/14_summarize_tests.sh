#!/usr/bin/env bash
# Resume un fichero de salida de pytest -ra: fallos por fichero y causas distintas de "LFS pointer".
f="$1"
echo "== resumen: $(tail -1 "$f")"
echo "== FAILED/ERROR por fichero"
grep -E "^(FAILED|ERROR) " "$f" | sed -E 's/^(FAILED|ERROR) ([^:]+)::.*/\1 \2/' | sort | uniq -c
echo "== fallos por puntero Git LFS: $(grep -c 'is a Git LFS pointer' "$f")"
echo "== otras causas (líneas E distintas)"
grep -E "^E +" "$f" | grep -v "LFS pointer" | sed -E "s#$HOME#~#g" | sort | uniq -c | sort -rn | head -${2:-15}
echo "== SKIPPED (motivos)"
grep -E "^SKIPPED" "$f" | sed -E 's/^SKIPPED \[[0-9]+\] [^ ]+ //' | sort | uniq -c | sort -rn | head -15
