#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$(realpath "$0")")/env.sh"
source /opt/ros/humble/setup.bash
mkdir -p "$NATIVE"
cd "$NATIVE"
colcon build --base-paths "$RJ/third_party/aimdk/src/aimdk_msgs" --packages-select aimdk_msgs \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
source "$NATIVE/install/setup.bash"
python="$VENV/bin/python"
for mod in aimdk_cpp ros2_joy_cpp; do
    src="$RJ/packages/$mod"
    cmake -S "$src" -B "build/$mod" -DCMAKE_BUILD_TYPE=Release -DSKBUILD_PROJECT_NAME="$mod" \
        -DSKBUILD_PROJECT_VERSION=0.1.0 -DPython_EXECUTABLE="$python" \
        -Dpybind11_DIR="$("$python" -m pybind11 --cmakedir)" -DAIMDK_BUILD_TESTS=ON \
        -DCMAKE_INSTALL_PREFIX="$NATIVE/python"
    cmake --build "build/$mod" -j2
    cmake --install "build/$mod"
    cp -a "$src/src/$mod/." "python/$mod/"
done
ctest --test-dir build/aimdk_cpp --output-on-failure
PYTHONPATH="$NATIVE/python:${PYTHONPATH:-}" "$python" -c 'import aimdk_cpp, ros2_joy_cpp; print("Native modules OK")'
