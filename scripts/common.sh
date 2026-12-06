#!/usr/bin/env bash
# Shared local CLI configuration. Only source .env files you trust.
TARS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$TARS_ROOT/.env" ]; then
    set -a
    source "$TARS_ROOT/.env"
    set +a
fi

tars_curl() {
    curl --fail-with-body -H "X-API-Key: ${TARS_API_KEY:-}" "$@"
}
