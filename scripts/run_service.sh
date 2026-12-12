#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)"
PROJECT_ROOT="$(CDPATH= cd -- "${SCRIPT_DIR}/.." && pwd -P)"
cd "${PROJECT_ROOT}"

PORT="${PORT:-19003}"

if [ -n "${WEBSIM_PYTHON_BIN:-}" ]; then
  PYTHON_BIN="${WEBSIM_PYTHON_BIN}"
elif [ -x "${PROJECT_ROOT}/../.venvs/crs-break-moviebot/bin/python" ]; then
  PYTHON_BIN="${PROJECT_ROOT}/../.venvs/crs-break-moviebot/bin/python"
elif [ -x "/opt/anaconda3/bin/python3" ]; then
  PYTHON_BIN="/opt/anaconda3/bin/python3"
else
  PYTHON_BIN="$(command -v python3)"
fi

exec env PORT="${PORT}" "${PYTHON_BIN}" "${PROJECT_ROOT}/app.py"
