#!/usr/bin/env bash
# Run in Ubuntu. Only the two validated code mirrors are ever pruned.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
fail() { printf 'sync: %s\n' "$*" >&2; exit 2; }
[[ $# == 0 || ( $# == 1 && ( $1 == --snapshot-base || $1 == --unit-copy ) ) ||
    ( $# == 2 && $1 == --archive-active && $2 =~ ^[0-9a-f]{64}$ ) ]] ||
    fail "expected [--snapshot-base | --unit-copy | --archive-active <sha256>]"
if [[ -v ANTHROPIC_API_KEY ]]; then fail "ANTHROPIC_API_KEY presente"; fi
G="$HOME/melee-farm"
D="$G/dwm-code"
MD="$G/melee-llm-dwm"
BASE="$G/melee-llm-base"
vendor="$G/melee-llm/vendor"
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
if [[ $here == "$D" ]]; then
    K="/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios"
else
    K=$(realpath -e "$here/../../..")
fi
W="$K/melee-world-model-research"
M="$K/melee-llm-neutral2-pr"
src="$W/research/delay_world_model"
reg="$src/registry"
[[ $here == "$src" || $here == "$D" ]] || fail "unexpected source directory"
[[ -d $M && -d $vendor && -f $src/dwm/registry/access.py ]] || fail "required source or vendor missing"
check_dir() {
    local d="$1"
    [[ $(realpath -m -- "$d") == "$d" && ! -L $d && ( ! -e $d || -d $d ) ]] || fail "unexpected destination $d"
}
check_link() {
    local link="$1" target="$2"
    if [[ -L $link || -e $link ]]; then
        [[ -L $link && $(realpath -e -- "$link") == "$(realpath -e -- "$target")" ]] || fail "unexpected link $link"
    fi
}
for d in "$G" "$D" "$MD" "$BASE" "$src" "$M" "$reg" "$reg/baselines" "$src/experiments" \
         "$G"/{dwm-data,dwm-ckpt,dwm-runs,dwm-live/data/train/runs,dwm-phillip-batched,dwm-simlog}; do
    check_dir "$d"
done
check_link "$G/w" "$W"
check_link "$MD/vendor" "$vendor"
check_link "$BASE/vendor" "$vendor"
[[ ! -e $D/registry && ! -e $D/experiments && ! -L $D/registry && ! -L $D/experiments ]] || fail "registry or experiments in code mirror"
[[ ! -e $MD/data && ! -L $MD/data ]] || fail "data in farm code mirror"
exec 9<"$G"
flock -n 9 || fail "another sync in progress"
# Apply the same exclusions to both snapshots. Never follow vendor or open secrets.
excluded=(.git .venv __pycache__ .pytest_cache .env '.env.*' user.json 'id_rsa*' 'id_ed25519*'
          '*.key' '*.pem' '*.p12' '*.pfx' .netrc .npmrc .pypirc auth.json 'credentials*'
          'secrets*' '.secret*' 'token' 'token.*' 'tokens.*' '*.token' hf_token runpod_token
          '*.pt' '*.pth' '*.safetensors' '*.ckpt' '*.onnx' '*.iso' '*.slp' '*.npy' '*.npz'
          '*.jsonl' rows.json results.json contract.json contract.sha256 PREREG.sha256)
# DrvFS and ext4 can report the same size and timestamp after an edit.
# Check content for every included file before trusting a code mirror.
flags=(-a --checksum --safe-links)
guard=()
for pattern in "${excluded[@]}"; do
    flags+=("--exclude=$pattern")
    guard+=(-iname "$pattern" -o)
done
for d in "$D" "$MD" "$BASE"; do
    if [[ -d $d ]]; then
        hit=$(find "$d" \( -name __pycache__ -o -name .pytest_cache \) -prune -o \
            \( "${guard[@]}" -name '*.iso' -o \( -type l ! -path "$d/vendor" \) \) -print -quit) || fail "cannot inspect $d"
        [[ -z $hit ]] || fail "protected artifact in $d"
    fi
done
# No destination may have been modified while the other was being checked.
[[ ! -L $reg/baselines/m_base_tree.json ]] || fail "unexpected manifest link"
farm_flags=("${flags[@]}" --exclude=/vendor --exclude=/data/)
export PYTHONPATH="$src"
if [[ ! -d $BASE ]]; then
    [[ ${1:-} == --snapshot-base && ! -e $reg/baselines/m_base_tree.json ]] || fail "missing original baseline"
    stage=$(mktemp -d "$G/.melee-llm-base.XXXXXXXX")
    rsync "${farm_flags[@]}" "$M/" "$stage/"
    [[ -z $(rsync "${farm_flags[@]}" -nci "$M/" "$stage/") ]] || fail "sources changed during snapshot"
    ln -s "$vendor" "$stage/vendor"
    # find does not traverse symlinks. Never chmod the shared vendor.
    find "$stage" -type f -exec chmod a-w {} +
    find "$stage" -type d -exec chmod a-w {} +
    mv -Tn -- "$stage" "$BASE"
    [[ ! -e $stage ]] || fail "baseline appeared concurrently"
    python3 -B "$src/tools/snapshot.py" create "$BASE" "$reg/baselines/m_base_tree.json"
fi
[[ -L $BASE/vendor ]] || fail "missing baseline vendor"
python3 -B "$src/tools/snapshot.py" verify "$BASE" "$reg/baselines/m_base_tree.json"
if [[ ${1:-} == --archive-active ]]; then
    # Preserve the gated bytes of an already launched F1 worker. No data or vendor.
    # The snapshots are never entry points for gates, training or campaigns.
    storage="$G/dwm-archives"
    check_dir "$storage"
    mkdir -p "$storage"
    target="$storage/$2"
    revision="$2"
    check_dir "$target"
    verify_archive() {
        (cd "$src" && python3 -B -m dwm.train.matrix_archive "$G" "$revision" "$@")
    }
    verify_archive
    if [[ ! -e $target ]]; then
        temp=$(mktemp -d "$storage/.staging.XXXXXXXX")
        check_dir "$temp"
        mkdir "$temp/dwm-code" "$temp/melee-llm-dwm"
        rsync "${flags[@]}" --exclude=/registry/ --exclude=/experiments/ "$D/" "$temp/dwm-code/"
        rsync "${farm_flags[@]}" "$MD/" "$temp/melee-llm-dwm/"
        [[ -z $(find "$temp" -type l -print -quit) ]] || fail "link in archived code"
        find "$temp" -type f -exec chmod a-w {} +
        find "$temp" -type d -exec chmod a-w {} +
        verify_archive "$temp"
        mv -Tn -- "$temp" "$target"
        [[ ! -e $temp ]] || fail "archive appeared concurrently"
    fi
    verify_archive "$target"
    printf 'archive=%s\n' "$target"
    exit 0
fi
if [[ ${1:-} == --unit-copy ]]; then
    # Non-destructive staging for offline checks while an earlier revision runs.
    # No campaign, training or gate runs here. Neither active mirror is replaced.
    target=$(mktemp -d "$G/dwm-check.XXXXXXXX")
    check_dir "$target"
    mkdir "$target/dwm-code" "$target/melee-llm-dwm"
    rsync "${farm_flags[@]}" "$M/" "$target/melee-llm-dwm/"
    rsync "${flags[@]}" --exclude=/registry/ --exclude=/experiments/ "$src/" "$target/dwm-code/"
    [[ ! -e $target/dwm-code/registry && ! -e $target/dwm-code/experiments &&
        ! -e $target/melee-llm-dwm/vendor && ! -e $target/melee-llm-dwm/data ]] || fail "invalid unit copy"
    ln -s "$vendor" "$target/melee-llm-dwm/vendor"
    printf 'offline-copy=%s\n' "$target"
    exit 0
fi
rsync "${farm_flags[@]}" --delete "$M/" "$MD/"
[[ -L $MD/vendor ]] || ln -s "$vendor" "$MD/vendor"
rsync "${flags[@]}" --delete --exclude=/registry/ --exclude=/experiments/ "$src/" "$D/"
[[ -f $D/dwm/registry/access.py && ! -e $D/registry && ! -e $D/experiments ]] || fail "invalid DWM mirror"
[[ -L $G/w ]] || ln -s "$W" "$G/w"
mkdir -p "$src/experiments" "$G"/{dwm-data,dwm-ckpt,dwm-runs,dwm-live/data/train/runs,dwm-phillip-batched,dwm-simlog}
printf 'sync: code mirrors verified\n'
