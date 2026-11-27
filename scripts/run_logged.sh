#!/usr/bin/env bash
# From the repository root: bash scripts/run_logged.sh NAME COMMAND [ARG ...]
set -eu -o pipefail
cd "$(dirname "$0")/.."
if (( $# < 2 )) || [[ ! $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    echo "usage: bash scripts/run_logged.sh NAME COMMAND [ARG ...]" >&2
    exit 2
fi
stage=$1
shift
mkdir -p runs
prefix="${stage}-console"
if [[ $stage == b0-pilot ]]; then
    prefix=b0-launch
fi
log_dir=$(mktemp -d "runs/${prefix}-XXXXXXXX")
log="$log_dir/console.log"
touch "$log"
# Rename each link atomically so that a follower can reopen it between launches.
for alias in "$stage-latest.log" live.log; do
    ln -s "$(basename "$log_dir")/console.log" "$log_dir/$alias"
    mv -Tf "$log_dir/$alias" "runs/$alias"
done
export PYTHONUNBUFFERED=1
export MINI_MOTIF_LOG_DIR="$PWD/$log_dir"
export MINI_MOTIF_LOG_STAGE="$stage"
(
    printf '[%s] %s started\n' "$(date -Is)" "$stage"
    printf 'log %s/%s\n' "$PWD" "$log"
    printf 'command'
    printf ' %q' "$@"
    printf '\n'
    if "$@"; then
        rc=0
    else
        rc=$?
    fi
    printf '[%s] %s exited with status %d\n' "$(date -Is)" "$stage" "$rc"
    exit "$rc"
) 2>&1 | tee -a "$log"
