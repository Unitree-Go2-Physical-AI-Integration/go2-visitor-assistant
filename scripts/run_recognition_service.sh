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

PYTHON_BIN="${RECOGNITION_SERVICE_PYTHON:-/usr/bin/python3}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python runtime not executable: ${PYTHON_BIN}" >&2
  exit 1
fi

export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"

"${PYTHON_BIN}" -m go2_visitor_assistant.recognition.ws_service "$@"
