#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$(realpath "$0")")/robojudo_plus/env.sh"
if [[ ! -d "$RJ/.git" ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/chifongip/RoboJuDo-Plus.git "$RJ"
    git -C "$RJ" sparse-checkout init --cone
    git -C "$RJ" sparse-checkout set robojudo scripts assets/robots/x2 assets/models/x2/locomanipulation packages/aimdk_cpp packages/ros2_joy_cpp third_party/aimdk
    git -C "$RJ" checkout --detach "$REV"
fi
if [[ $(git -C "$RJ" rev-parse HEAD) != "$REV" ]]; then
    echo 'RoboJuDo version mismatch. Set ROBOJUDO_DIR to a new directory for the pinned checkout.' >&2
    exit 1
fi
if [[ ! -x "$VENV/bin/python" ]]; then uv venv --python 3.11 "$VENV"; fi
if ! "$VENV/bin/python" -c 'import torch' 2>/dev/null; then
    uv pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cpu torch
fi
uv pip install --python "$VENV/bin/python" -r "$ROOT/robojudo_plus/requirements.txt"
if [[ ${1:-sim} == native ]]; then
    git -C "$RJ" submodule update --init --depth 1 third_party/aimdk packages/aimdk_cpp packages/ros2_joy_cpp
    bash "$ROOT/robojudo_plus/build_native.sh"
fi
