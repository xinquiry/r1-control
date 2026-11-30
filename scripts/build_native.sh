#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK_DIR="${1:-${R1_SDK_DIR:-${REPO_ROOT}/third_party/r1-7a_sdk}}"
BUILD_DIR="${REPO_ROOT}/build/native"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Native motor_controller library is Linux-only (x86_64/aarch64)." >&2
  echo "On macOS, run with --mock for offline kinematics & Web UI development." >&2
  exit 1
fi

if [[ ! -d "${SDK_DIR}/thirdparty/motor_controller" ]]; then
  if [[ "${SDK_DIR}" == "${REPO_ROOT}/third_party/r1-7a_sdk" && -d "${REPO_ROOT}/.git" ]]; then
    echo "Initializing third_party/r1-7a_sdk submodule..."
    git -C "${REPO_ROOT}" submodule update --init --recursive third_party/r1-7a_sdk
  fi
fi

if [[ ! -d "${SDK_DIR}/thirdparty/motor_controller" ]]; then
  echo "ERROR: Official R1-7A SDK not found at: ${SDK_DIR}" >&2
  echo "Run 'git submodule update --init --recursive' or pass R1_SDK_DIR." >&2
  exit 1
fi

PY_EXE="$(uv run --project "${REPO_ROOT}" python -c 'import sys; print(sys.executable)')"
PYBIND11_DIR="$(uv run --project "${REPO_ROOT}" python -c 'import pybind11; print(pybind11.get_cmake_dir())')"

echo "Building r1_control._native"
echo "  SDK_DIR      = ${SDK_DIR}"
echo "  Python       = ${PY_EXE}"
echo "  pybind11_DIR = ${PYBIND11_DIR}"

cmake -S "${REPO_ROOT}/cpp" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DR1_SDK_DIR="${SDK_DIR}" \
  -DPython3_EXECUTABLE="${PY_EXE}" \
  -Dpybind11_DIR="${PYBIND11_DIR}"

cmake --build "${BUILD_DIR}" -j"$(nproc)"

SO_FILE="$(find "${BUILD_DIR}" -maxdepth 1 -name '_native*.so' | head -n 1)"
if [[ -z "${SO_FILE}" ]]; then
  echo "ERROR: Built _native*.so not found in ${BUILD_DIR}" >&2
  exit 1
fi

cp -f "${SO_FILE}" "${REPO_ROOT}/src/r1_control/"
echo "Installed: ${REPO_ROOT}/src/r1_control/$(basename "${SO_FILE}")"
