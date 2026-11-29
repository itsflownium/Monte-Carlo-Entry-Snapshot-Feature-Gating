#!/usr/bin/env bash
# Sync the local project to the GPU machine and run a command there.
#   scripts/remote.sh sync                 # just sync
#   scripts/remote.sh run <cmd...>         # sync, then run <cmd> in ~/ash on the GPU machine
#   scripts/remote.sh pull <remote-path>   # copy results back (into ./results by default)
set -euo pipefail
HOST="${ASH_HOST:-ash-gpu}"
REMOTE_DIR="${ASH_REMOTE_DIR:-ash}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"

sync() {
  rsync -az --delete \
    --exclude '.git/' --exclude '.venv*/' --exclude '__pycache__/' --exclude '*.pyc' \
    --exclude 'results/' --exclude 'runs/' --exclude '.pytest_cache/' --exclude 'calib_out/' \
    --exclude 'exports/' --exclude 'envs/' --exclude 'logs/' --exclude 'src/ash/calibrations/' \
    "$HERE/" "$HOST:$REMOTE_DIR/"
}

case "${1:-}" in
  sync) sync ;;
  run)
    shift
    sync
    ssh -o BatchMode=yes "$HOST" "export PATH=\$HOME/.local/bin:\$PATH; cd ~/$REMOTE_DIR && $*"
    ;;
  pull)
    shift
    mkdir -p "$HERE/results"
    rsync -az "$HOST:$REMOTE_DIR/$1" "$HERE/results/"
    ;;
  *) echo "usage: $0 {sync|run <cmd>|pull <path>}" >&2; exit 2 ;;
esac
