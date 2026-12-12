#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
exec python3 play_sim2sim.py . "$PWD/robot/model_info/scene.xml" "$@"
