#!/usr/bin/env bash
set -euo pipefail

readonly PYTHON_VERSION="3.13.3"
readonly VENV_DIR=".venv"

cd "$(dirname "${BASH_SOURCE[0]}")"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${PWD}/.cache/uv}"

if ! command -v uv >/dev/null 2>&1; then
  printf '%s\n' \
    "uv ist noch nicht installiert." \
    "Auf macOS installieren mit: brew install uv" \
    "Danach dieses Skript erneut starten: ./setup_env.sh"
  exit 1
fi

if [[ -x "${VENV_DIR}/bin/python" ]]; then
  current_version="$("${VENV_DIR}/bin/python" -c 'import platform; print(platform.python_version())')"
else
  current_version=""
fi

if [[ "${current_version}" == "${PYTHON_VERSION}" ]]; then
  printf 'Vorhandene Umgebung verwendet Python %s.\n' "${PYTHON_VERSION}"
elif [[ -n "${current_version}" ]]; then
  printf 'Ersetze .venv mit Python %s durch Python %s.\n' \
    "${current_version}" "${PYTHON_VERSION}"
  uv venv --clear --python "${PYTHON_VERSION}" "${VENV_DIR}"
else
  printf 'Erstelle .venv mit Python %s.\n' "${PYTHON_VERSION}"
  uv venv --python "${PYTHON_VERSION}" "${VENV_DIR}"
fi

uv pip install --python "${VENV_DIR}/bin/python" -r requirements.txt

printf '%s\n' \
  "" \
  "Einrichtung abgeschlossen." \
  "Umgebung aktivieren mit: source .venv/bin/activate"
