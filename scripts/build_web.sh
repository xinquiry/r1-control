#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}/web"

if [[ ! -d node_modules ]]; then
  npm install
fi
npm run build
echo "Built frontend into ${REPO_ROOT}/web/dist"
