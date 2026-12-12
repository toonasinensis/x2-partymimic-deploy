# Shared locations. Keep RoboJuDo and its optional native build outside this repo.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RJ="${ROBOJUDO_DIR:-$(dirname "$ROOT")/RoboJuDo-Plus}"
REV=f7bb21c37f9b1a7587484dbfc40e3fd89b16ce4a
VENV="${ROBOJUDO_VENV:-$RJ/.venv}"
NATIVE="${ROBOJUDO_NATIVE:-$RJ/.x2_native}"
