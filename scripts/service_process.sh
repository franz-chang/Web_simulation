#!/usr/bin/env bash

websim_port_pids() {
  if command -v ss >/dev/null 2>&1; then
    ss -H -ltnp "sport = :${PORT}" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u || true
  else
    lsof -tiTCP:"${PORT}" -sTCP:LISTEN 2>/dev/null | sort -u || true
  fi
}

websim_process_cwd() {
  local pid="$1"
  if [[ -d "/proc/${pid}" ]]; then
    readlink -f "/proc/${pid}/cwd" 2>/dev/null || true
  else
    lsof -a -p "${pid}" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p' | head -1 || true
  fi
}

websim_owned_pids() {
  local pid
  while read -r pid; do
    [[ -n "${pid}" ]] || continue
    if [[ "$(websim_process_cwd "${pid}")" == "${PROJECT_ROOT}" ]]; then
      printf '%s\n' "${pid}"
    fi
  done < <(websim_port_pids)
}
