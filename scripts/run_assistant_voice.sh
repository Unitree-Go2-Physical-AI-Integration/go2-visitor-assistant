#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ -f .env ]]; then
  # shellcheck disable=SC1091
  set -a
  source .env
  set +a
fi

PIDS=()
RECOGNITION_WS_HOST="${RECOGNITION_WS_HOST:-127.0.0.1}"
RECOGNITION_WS_PORT="${RECOGNITION_WS_PORT:-8765}"

start_bg() {
  local name="$1"
  shift
  echo "[launch] starting ${name}..."
  "$@" &
  local pid=$!
  PIDS+=("${pid}")

  sleep 0.8
  if ! kill -0 "${pid}" 2>/dev/null; then
    echo "[launch] ${name} failed to start." >&2
    wait "${pid}" || true
    exit 1
  fi
  echo "[launch] ${name} pid=${pid}"
}

is_local_host() {
  local host="$1"
  [[ -z "${host}" || "${host}" == "127.0.0.1" || "${host}" == "localhost" || "${host}" == "::1" ]]
}

is_port_listening() {
  local port="$1"
  if command -v ss >/dev/null 2>&1; then
    if ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "(^|:)${port}$"; then
      return 0
    fi
  fi
  if command -v lsof >/dev/null 2>&1; then
    lsof -iTCP:"${port}" -sTCP:LISTEN -t >/dev/null 2>&1
    return $?
  fi
  return 1
}

cleanup() {
  local code=$?
  trap - EXIT INT TERM
  for ((i=${#PIDS[@]}-1; i>=0; i--)); do
    local pid="${PIDS[$i]}"
    if kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  if ((${#PIDS[@]} > 0)); then
    wait "${PIDS[@]}" 2>/dev/null || true
  fi
  exit "${code}"
}
trap cleanup EXIT INT TERM

if is_local_host "${RECOGNITION_WS_HOST}"; then
  if is_port_listening "${RECOGNITION_WS_PORT}"; then
    echo "[launch] recognition_service already listening on :${RECOGNITION_WS_PORT}; reusing existing service."
  else
    start_bg "recognition_service" "${ROOT_DIR}/scripts/run_recognition_service.sh"
  fi
else
  echo "[launch] RECOGNITION_WS_HOST=${RECOGNITION_WS_HOST}; skipping local recognition_service launch."
fi

echo "[launch] starting assistant (voice mode, single runtime)..."
"${ROOT_DIR}/scripts/run_assistant_orchestrator.sh" voice "$@"
