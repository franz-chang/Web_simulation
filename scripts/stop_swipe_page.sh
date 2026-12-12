#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)"
PROJECT_ROOT="$(CDPATH= cd -- "${SCRIPT_DIR}/.." && pwd -P)"
cd "${PROJECT_ROOT}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-19003}"
source "${SCRIPT_DIR}/service_process.sh"

PIDS="$(websim_owned_pids)"

if [ -z "${PIDS}" ]; then
  echo "[INFO] No WebSim service listening on ${HOST}:${PORT}"
  exit 0
fi

echo "[INFO] Stopping WebSim service on ${HOST}:${PORT} ..."
echo "[INFO] Target PID(s): ${PIDS//$'\n'/ }"
kill ${PIDS} || true

STOPPED=0
for _ in $(seq 1 20); do
  if [ -z "$(websim_owned_pids)" ]; then
    STOPPED=1
    break
  fi
  sleep 0.25
done

if [ "${STOPPED}" -ne 1 ]; then
  FORCE_PIDS="$(websim_owned_pids)"
  if [ -n "${FORCE_PIDS}" ]; then
    echo "[WARN] Graceful shutdown timed out, force killing PID(s): ${FORCE_PIDS//$'\n'/ }"
    kill -9 ${FORCE_PIDS} || true
  fi
fi

if [ -n "$(websim_owned_pids)" ]; then
  echo "[ERROR] Failed to stop service on ${HOST}:${PORT}" >&2
  exit 1
fi

echo "[OK] WebSim service stopped on ${HOST}:${PORT}"
