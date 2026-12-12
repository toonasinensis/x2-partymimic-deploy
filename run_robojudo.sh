#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$(realpath "$0")")/robojudo_plus/env.sh"
cd "$ROOT"
if [[ ! -x "$VENV/bin/python" || $(git -C "$RJ" rev-parse HEAD) != "$REV" ]]; then
    echo 'Run bash setup_robojudo.sh first with a clean ROBOJUDO_DIR.' >&2
    exit 1
fi
sha256sum --quiet -c SHA256SUMS
if [[ ${1:-sim} == monitor || ${1:-sim} == joy || ${1:-sim} == real ]]; then
    source /opt/ros/humble/setup.bash
    source "$NATIVE/install/setup.bash"
    export PYTHONPATH="$NATIVE/python:${PYTHONPATH:-}"
fi
export PYTHONPATH="$RJ:$ROOT:${PYTHONPATH:-}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$VENV/bin/python" -m robojudo_plus.run "$@"
