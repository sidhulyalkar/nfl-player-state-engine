#!/usr/bin/env bash
# One-command local run: Python Product API (:8000) + frontend (:3000).
# The frontend proxies /api/pse to :8000, so running only `npm run dev`
# leaves every fetch failing with 502. This starts both and stops both.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; fi

if ! "$PY" -c "import fastapi, uvicorn" 2>/dev/null; then
  echo "Installing Python API deps into .venv (first run only)..."
  python3 -m venv .venv
  .venv/bin/pip install -e '.[api]'
  PY=.venv/bin/python
fi

# Demo league + projection artifact (gitignored, safe to re-seed).
if [ ! -f artifacts/predictions/product_player_values.csv ]; then
  PYTHONPATH=src "$PY" scripts/seed_product_demo.py
fi

# Without a trusted schedule provenance mode, /v1/nfl/state fails closed.
# SYNTHETIC_DEMO matches the seeded demo; use LIVE_OFFICIAL with real data.
export PSE_SCHEDULES_DATA_MODE="${PSE_SCHEDULES_DATA_MODE:-SYNTHETIC_DEMO}"

PYTHONPATH=src "$PY" -m player_state_engine.api &
API_PID=$!
trap 'kill $API_PID 2>/dev/null || true' EXIT INT TERM

for _ in $(seq 1 30); do
  curl -fsS http://localhost:8000/health >/dev/null 2>&1 && break
  sleep 1
done
curl -fsS http://localhost:8000/health >/dev/null || { echo "Python API failed to start"; exit 1; }

echo "API:      http://localhost:8000/health"
echo "Frontend: http://localhost:3000/?demo  and  http://localhost:3000/?workspace=sunday"
cd apps/gemini-fantasy-console
[ -d node_modules ] || npm install
npm run dev
