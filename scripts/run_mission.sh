#!/usr/bin/env bash
# Runs only against PX4 SITL, sharing its container network namespace.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$TARS_ROOT"
mkdir -p output
exec docker compose -f compose.yaml -f compose.simulation.yaml --profile simulation \
    run --build --rm \
    -e "MISSION_ID=${MISSION_ID:-mission_$(date +%Y%m%d_%H%M%S)}" \
    -e "DRONE_ID=${DRONE_ID:-tars-sim-01}" \
    -e "FAULT_SCENARIO=${FAULT_SCENARIO:-}" \
    mission
