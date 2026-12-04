#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK_DIR="${1:-${R1_SDK_DIR:-${REPO_ROOT}/third_party/r1-7a_sdk}}"
BUILD_DIR="${REPO_ROOT}/build/native"

if [[ "$(uname -s)" == "Darwin" ]]; then
  # Unitree ships libmotor_controller only as closed Linux .so files. On macOS we compile
  # a source-compatible reimplementation (cpp/macos, verified byte-for-byte against the
  # official library by cpp/macos/golden/run_golden.sh) straight into the extension.
  PY_EXE="$(uv run --project "${REPO_ROOT}" python -c 'import sys; print(sys.executable)')"
  PYBIND_INC="$("${PY_EXE}" -m pybind11 --includes)"
  EXT_SUFFIX="$("${PY_EXE}" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
  OUT="${REPO_ROOT}/src/r1_control/_native${EXT_SUFFIX}"
  echo "Building r1_control._native for macOS"
  echo "  Python = ${PY_EXE}"
  # shellcheck disable=SC2086
  c++ -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -fPIC -shared -undefined dynamic_lookup \
    ${PYBIND_INC} \
    -I"${REPO_ROOT}/cpp/macos/include" -I"${REPO_ROOT}/cpp" \
    "${REPO_ROOT}/cpp/bindings.cpp" \
    "${REPO_ROOT}/cpp/macos/src/MotorProtocol.cpp" \
    "${REPO_ROOT}/cpp/macos/src/SerialPort.cpp" \
    -framework IOKit -o "${OUT}"
  echo "Installed: ${OUT}"
  exit 0
fi

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Native motor_controller library is Linux-only (x86_64/aarch64) or macOS (reimplementation)." >&2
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
