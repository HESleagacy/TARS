#!/usr/bin/env bash
# Portable simulation wrapper. Never stops the application databases.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$TARS_ROOT"
compose=(docker compose -f compose.yaml -f compose.simulation.yaml --profile simulation)
case "${1:-start}" in
    start)
        mkdir -p output
        "${compose[@]}" up --build -d px4-sitl
        echo "Wait for simulator readiness, then run ./scripts/run_mission.sh"
        ;;
    --build) "${compose[@]}" build px4-sitl mission ;;
    --stop) "${compose[@]}" stop px4-sitl ;;
    --logs) "${compose[@]}" logs -f px4-sitl ;;
    --status) "${compose[@]}" ps px4-sitl ;;
    --help) echo "Usage: $0 [start|--build|--stop|--logs|--status]" ;;
    *) echo "Unknown command: $1" >&2; exit 1 ;;
esac
