#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && $1 =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ && $2 =~ ^[1-9][0-9]*$ ]] || exit 2
id=$1
run="$DWM_RUNS/$id"
[[ -s $DWM_EXP/$id/contract.json && $(realpath -m "$run") == "$run" ]] || exit 2
mkdir -p "$run"
for file in launch.lock supervisor.pid supervisor.pid.new supervisor.log; do
    target="$run/$file"
    [[ ! -L "$target" && ( ! -e "$target" || ( -f "$target" && $(stat -c %h -- "$target") == 1 ) ) ]] || exit 2
done
exec 9>>"$run/launch.lock"
flock -n 9 || { echo "supervisor already active" >&2; exit 3; }
pidfile="$run/supervisor.pid"
if [[ -f $pidfile ]]; then
    read -r old < "$pidfile"
    if [[ $old =~ ^[1-9][0-9]*$ && -e /proc/$old/status ]] && ! grep -q '^State:.*Z' /proc/"$old"/status; then
        echo "supervisor already active" >&2
        exit 3
    fi
fi
# The supervisor inherits fd 9, so no second launcher can race pid publication.
setsid nohup bash -c '
    set -euo pipefail
    tmp=$(mktemp "$1/.supervisor.pid.XXXXXXXX")
    echo "$$" > "$tmp"
    mv -T -- "$tmp" "$1/supervisor.pid"
    exec "$PY" -m dwm.farm.supervisor run --exp "$2" --jobs "$3"
' dwm-launch "$run" "$id" "$2" >> "$run/supervisor.log" 2>&1 < /dev/null &
child=$!
for _ in {1..100}; do
    if [[ -s $pidfile && $(cat "$pidfile") == "$child" ]]; then
        echo "supervisor $child"
        exit 0
    fi
    sleep 0.02
done
echo "supervisor did not register a pid" >&2
exit 1
