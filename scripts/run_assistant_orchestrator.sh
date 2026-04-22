#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-text}"
shift || true

if [[ "${MODE}" != "text" && "${MODE}" != "voice" ]]; then
  echo "Usage: $0 [text|voice] [assistant-args...]" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ -f .env ]]; then
  # shellcheck disable=SC1091
  set -a
  source .env
  set +a
fi

if [[ ! -d .venv ]]; then
  echo ".venv not found in ${ROOT_DIR}. Create it and install requirements first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate

RAI_CORE_SRC_DEFAULT="${ROOT_DIR}/../rai-main/src/rai_core"
RAI_CORE_SRC="${RAI_CORE_SRC:-${RAI_CORE_SRC_DEFAULT}}"

export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
if [[ -d "${RAI_CORE_SRC}" ]]; then
  export PYTHONPATH="${RAI_CORE_SRC}:${PYTHONPATH}"
fi
export RECOGNITION_TRANSPORT="${RECOGNITION_TRANSPORT:-remote}"

if [[ "${MODE}" == "voice" ]]; then
  UNITREE_GO2_CONTROLLER_SRC_DEFAULT="${ROOT_DIR}/../Unitree_go2_robot_controller/src"
  UNITREE_GO2_CONTROLLER_SRC="${UNITREE_GO2_CONTROLLER_SRC:-${UNITREE_GO2_CONTROLLER_SRC_DEFAULT}}"
  UNITREE_GO2_CONTROLLER_SITE_PACKAGES_DEFAULT="${ROOT_DIR}/../Unitree_go2_robot_controller/.venv/lib/python3.11/site-packages"
  UNITREE_GO2_CONTROLLER_SITE_PACKAGES="${UNITREE_GO2_CONTROLLER_SITE_PACKAGES:-${UNITREE_GO2_CONTROLLER_SITE_PACKAGES_DEFAULT}}"

  if [[ ! -d "${UNITREE_GO2_CONTROLLER_SRC}" ]]; then
    echo "UNITREE_GO2_CONTROLLER_SRC not found: ${UNITREE_GO2_CONTROLLER_SRC}" >&2
    exit 1
  fi
  if [[ ! -d "${UNITREE_GO2_CONTROLLER_SITE_PACKAGES}" ]]; then
    echo "UNITREE_GO2_CONTROLLER_SITE_PACKAGES not found: ${UNITREE_GO2_CONTROLLER_SITE_PACKAGES}" >&2
    exit 1
  fi
  export PYTHONPATH="${UNITREE_GO2_CONTROLLER_SRC}:${UNITREE_GO2_CONTROLLER_SITE_PACKAGES}:${PYTHONPATH}"
  python -m go2_visitor_assistant.assistant.voice_runtime "$@"
else
  python -m go2_visitor_assistant.assistant.orchestrator "$@"
fi
