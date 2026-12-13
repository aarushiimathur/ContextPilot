#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
export CONTEXTPILOT_HOST=127.0.0.1
export CONTEXTPILOT_PORT="${CONTEXTPILOT_PORT:-8000}"
export CONTEXTPILOT_API_PROXY="http://127.0.0.1:$CONTEXTPILOT_PORT"
web_port="${CONTEXTPILOT_WEB_PORT:-5173}"
python -m contextpilot.api &
backend=$!
(cd frontend && exec node node_modules/vite/bin/vite.js --host 127.0.0.1 --port "$web_port" --strictPort) &
frontend=$!
trap 'kill "$backend" "$frontend" 2>/dev/null || true' EXIT INT TERM
printf 'Dashboard http://127.0.0.1:%s\n' "$web_port"
wait "$frontend"
