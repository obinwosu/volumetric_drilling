#!/bin/bash
# Rebuild the volumetric drilling plugin, then leave you in this directory
# so you can run: python3 study_gui.py
#
# Use:  source ./rebuild.sh
# (plain ./rebuild.sh still builds, but the directory change will not stick)

REPO_ROOT="/home/amunawa2/obi_dev/volumetric_drilling_VRE"
BUILD_DIR="${REPO_ROOT}/build"
GUI_DIR="${REPO_ROOT}/scripts/study_gui"

cd "${BUILD_DIR}" || return 1 2>/dev/null || exit 1
echo "Building in ${BUILD_DIR} ..."
make -j"$(nproc)"
status=$?

cd "${GUI_DIR}" || return 1 2>/dev/null || exit 1

if [ "${status}" -eq 0 ]; then
    echo "Build succeeded. Now in ${GUI_DIR}"
    echo "Run: python3 study_gui.py"
else
    echo "Build failed (exit ${status}). Still in ${GUI_DIR}"
fi

return "${status}" 2>/dev/null || exit "${status}"
