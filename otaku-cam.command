#!/bin/zsh
set -e
cd "$(dirname "$0")"

export MPLCONFIGDIR="${TMPDIR:-/tmp}/otaku-cam-mpl"
mkdir -p "$MPLCONFIGDIR"

echo "[OtakuCam] Iniciando hand-tracking otaku..."
exec .venv/bin/python main.py "$@"
