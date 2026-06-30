#!/usr/bin/env bash
set -euo pipefail

PYTHON="${1:-python}"
VENV_DIR="${2:-.venv}"

echo "Creating venv in ${VENV_DIR}"
"${PYTHON}" -m venv "${VENV_DIR}"
echo "To activate: source ${VENV_DIR}/bin/activate"

