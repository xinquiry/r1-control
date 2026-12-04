#!/usr/bin/env bash
# Byte-for-byte check of the macOS MotorProtocol against Unitree's official library.
# Requires Docker (runs the official aarch64 libmotor_controller.so in linux/arm64).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SDK_MC="third_party/r1-7a_sdk/thirdparty/motor_controller"
OUT_DIR="${REPO_ROOT}/build/golden"
IMAGE="${GOLDEN_IMAGE:-gcc:13}"
mkdir -p "${OUT_DIR}"

echo "[1/3] Official library (docker ${IMAGE}, linux/arm64)"
docker run --rm --platform linux/arm64 -v "${REPO_ROOT}:/src:ro" -v "${OUT_DIR}:/out" "${IMAGE}" bash -c "
  set -e
  g++ -std=c++17 -O0 -I/src/${SDK_MC}/include /src/cpp/macos/golden/golden_dump.cpp \
      -L/src/${SDK_MC}/lib/aarch64 -lmotor_controller -lpthread -o /tmp/golden_official
  LD_LIBRARY_PATH=/src/${SDK_MC}/lib/aarch64 /tmp/golden_official > /out/official.txt 2>/dev/null
"

echo "[2/3] macOS reimplementation"
c++ -std=c++17 -O2 -ffp-contract=off -I"${REPO_ROOT}/cpp/macos/include" \
    "${REPO_ROOT}/cpp/macos/golden/golden_dump.cpp" "${REPO_ROOT}/cpp/macos/src/MotorProtocol.cpp" \
    -o "${OUT_DIR}/golden_macos"
"${OUT_DIR}/golden_macos" > "${OUT_DIR}/macos.txt" 2>/dev/null

echo "[3/3] Compare"
wc -l "${OUT_DIR}/official.txt" "${OUT_DIR}/macos.txt"
if cmp -s "${OUT_DIR}/official.txt" "${OUT_DIR}/macos.txt"; then
  echo "GOLDEN OK: outputs are byte-identical"
else
  echo "GOLDEN MISMATCH:"; diff "${OUT_DIR}/official.txt" "${OUT_DIR}/macos.txt" | head -40; exit 1
fi
