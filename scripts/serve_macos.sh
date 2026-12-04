#!/usr/bin/env bash
# Run the R1 control server on macOS with the arm plugged in directly.
#
# Wraps `r1 serve` in `caffeinate` so the Mac cannot idle-sleep or blank the display while the
# arm is powered. If the host sleeps, the control loop freezes and the motors fall back to
# their own timeout damping, so the arm sinks.
#
# Usage: ./scripts/serve_macos.sh [extra `r1 serve` args]      (R1_CONFIG is honoured)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "serve_macos.sh is for macOS; on Linux run: uv run r1 serve --host 0.0.0.0 --port 8090" >&2
  exit 1
fi

export PYTHONUNBUFFERED=1
exec caffeinate -dims uv run r1 serve --host 127.0.0.1 --port 8090 "$@"
