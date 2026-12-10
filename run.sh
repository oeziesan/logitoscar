#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
PORT="${1:-8000}"
PY="${PYTHON:-/usr/bin/python3}"
echo "logitoscar -> http://localhost:${PORT}"
exec "$PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" --reload
