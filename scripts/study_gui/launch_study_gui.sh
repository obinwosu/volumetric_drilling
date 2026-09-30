#!/usr/bin/env bash
# Launch the study GUI the same way an interactive terminal would:
# ROS Noetic, AMBF, this checkout's plugin, and Anaconda's Python.
# Working directory must be scripts/study_gui (gui_setup.yaml paths are relative).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

set +u
if [[ -f /opt/ros/noetic/setup.bash ]]; then
    # shellcheck disable=SC1091
    source /opt/ros/noetic/setup.bash
fi
if [[ -f "${HOME}/ambf/build/devel/setup.bash" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/ambf/build/devel/setup.bash"
fi
if [[ -f "${HOME}/ros_ws/devel/setup.bash" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/ros_ws/devel/setup.bash"
fi
if [[ -f "${REPO_ROOT}/build/devel/setup.bash" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/build/devel/setup.bash"
fi
if [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/anaconda3/etc/profile.d/conda.sh"
    conda activate base
fi
set -u

cd "${SCRIPT_DIR}"

# AMBF's ROS pieces expect a master. Start one only if it is not already up.
if command -v rosnode >/dev/null 2>&1; then
    if ! timeout 2 rosnode list >/dev/null 2>&1; then
        nohup roscore >/tmp/study_gui_roscore.log 2>&1 &
        disown || true
    fi
fi

exec python3 "${SCRIPT_DIR}/study_gui.py"
