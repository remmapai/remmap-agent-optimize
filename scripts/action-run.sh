#!/usr/bin/env bash
set -euo pipefail

ACTION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ACTION_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

TARGET="${INPUT_PATH:-.}"
FMT="${INPUT_FORMAT:-text}"
FAIL_ON="${INPUT_FAIL_ON:-high}"
SARIF_FILE="${INPUT_SARIF_FILE:-}"

if [[ -n "${SARIF_FILE}" ]]; then
  python3 -m remmap_agent_optimize scan "${TARGET}" --format sarif --fail-on never --output "${SARIF_FILE}"
fi

python3 -m remmap_agent_optimize scan "${TARGET}" --format "${FMT}" --fail-on "${FAIL_ON}"
