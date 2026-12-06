#!/usr/bin/env bash
# Start the Phase 5 Groq Reasoning API server.
#
# Usage:
#   ./scripts/start_reasoning_api.sh
#
# Requires:
#   - Redis running (docker compose -f docker/docker-compose.yml up redis -d)
#   - Phase 4 Incident API running (./scripts/start_incident_api.sh)
#   - Python venv activated with dependencies installed
#   - GROQ_API_KEY set for live reasoning (optional for startup)

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

HOST="${REASONING_API_HOST:-127.0.0.1}"
PORT="${REASONING_API_PORT:-8004}"

echo "Starting Phase 5 Groq Reasoning API on ${HOST}:${PORT}..."
echo "Phase 4 API: ${PHASE4_API_URL:-http://localhost:8003}"
echo "Redis configured via REDIS_URL"
echo "Groq model: ${GROQ_MODEL:-openai/gpt-oss-20b}"

if [ -z "${GROQ_API_KEY:-}" ]; then
    echo "WARNING: GROQ_API_KEY not set. Analysis endpoints will return configuration errors."
fi

PYTHONPATH=src exec .venv/bin/uvicorn \
    tars.phase5.api:app \
    --host "$HOST" \
    --port "$PORT"
