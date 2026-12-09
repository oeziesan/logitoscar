#!/usr/bin/env bash
# Jalankan web app logitoscar di http://localhost:8000
# Pakai: ./run.sh   (atau ./run.sh 8080 untuk port lain)
set -e
cd "$(dirname "$0")"
PORT="${1:-8000}"
PY="${PYTHON:-/usr/bin/python3}"
echo "logitoscar -> http://localhost:${PORT}"
exec "$PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" --reload
