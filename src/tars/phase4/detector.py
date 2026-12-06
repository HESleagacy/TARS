"""
Incident Detector (Collapser)
==============================
Converts matched state sequences into bounded incidents.

The detector:
1. Evaluates all states against deterministic rules.
2. Runs statistical detection (battery drop rate, altitude oscillation,
   sustained risk) and injects additional RuleMatches.
3. Groups consecutive matches of the same incident type.
4. Merges matches when the gap is below INCIDENT_MAX_GAP_MS.
5. Enforces minimum persistence thresholds (INCIDENT_MIN_STATES).
6. Produces stable incident IDs for deterministic repeated processing.
7. Preserves peak severity, peak risk, phases, and deduplicated evidence.

Immediate rules (sensor_health_failure, high_risk >= 0.8) bypass
the minimum persistence threshold.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

from .config import settings
from .models import Incident, IncidentType, RuleMatch, Severity
from .rules import evaluate_state
from .statistics import (
    detect_altitude_oscillation,
    detect_battery_drop_rate,
    detect_sustained_risk,
)


# Incident types that trigger immediately (min_states = 1)
_IMMEDIATE_TYPES = {
    IncidentType.SENSOR_HEALTH_FAILURE,
}

# Severity ordering for comparison
_SEVERITY_ORDER = {
    Severity.LOW: 0,
    Severity.MEDIUM: 1,
    Severity.HIGH: 2,
    Severity.CRITICAL: 3,
}


def _max_severity(a: Severity, b: Severity) -> Severity:
    """Return the higher severity."""
    return a if _SEVERITY_ORDER[a] >= _SEVERITY_ORDER[b] else b


def _generate_incident_id(
    mission_id: str,
    incident_type: str,
    start_sequence: int,
) -> str:
    """
    Generate a stable, deterministic incident ID.

    Based on mission_id + incident_type + start_sequence so that
    repeated processing of the same data produces the same IDs.
    """
    raw = f"{mission_id}:{incident_type}:{start_sequence}"
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return f"inc_{digest}"


def _is_immediate(match: RuleMatch) -> bool:
    """Check if a match should bypass persistence threshold."""
    if match.incident_type in _IMMEDIATE_TYPES:
        return True
    # High-risk at critical severity (risk >= 0.8) is also immediate
    if (
        match.incident_type == IncidentType.HIGH_RISK_STATE
        and match.severity == Severity.CRITICAL
    ):
        return True
    return False


def _run_statistical_detection(
    states: list[dict],
    matches_by_type: dict[IncidentType, list[RuleMatch]],
) -> None:
    """
    Run statistical detectors over the full state sequence and inject
    additional RuleMatch entries into *matches_by_type* in-place.

    Statistical detectors enrich the deterministic rule matches with
    trend-based evidence (battery drain rate, altitude oscillation,
    sustained risk).
    """
    if len(states) < 2:
        return

    indexed = {(kind, match.sequence): match for kind, matches in matches_by_type.items() for match in matches}

    def attach(indexes: range, kind: IncidentType, severity: Severity, evidence: list[str]) -> None:
        """Anchor evidence to its actual samples; count each sample once."""
        for index in indexes:
            state = states[index]
            sequence = state.get("sequence", index)
            existing = indexed.get((kind, sequence))
            if existing is not None:
                existing.evidence = list(dict.fromkeys(existing.evidence + evidence))
                existing.severity = _max_severity(existing.severity, severity)
            else:
                match = RuleMatch(
                    incident_type=kind, severity=severity, sequence=sequence,
                    elapsed_ms=state.get("elapsed_ms", 0),
                    phase=state.get("phase", "unknown"),
                    evidence=evidence, risk=state.get("risk", 0.0),
                )
                matches_by_type[kind].append(match)
                indexed[kind, sequence] = match

    for i in range(1, len(states)):
        pair = states[i - 1:i + 1]
        battery = [s.get("metrics", {}).get("battery_percent") for s in pair]
        if all(v is not None for v in battery):
            evidence = detect_battery_drop_rate(battery, [s.get("elapsed_ms", 0) for s in pair])
            if evidence:
                attach(range(i - 1, i + 1), IncidentType.BATTERY_DEGRADATION, Severity.HIGH, evidence)

    # Evaluate each bounded window independently instead of moving all matches
    # back to the beginning of the mission.
    altitude_window = min(10, len(states))
    for i in range(len(states) - altitude_window + 1):
        values = [s.get("metrics", {}).get("relative_altitude_m") for s in states[i:i + altitude_window]]
        if all(v is not None for v in values):
            evidence = detect_altitude_oscillation(values)
            if evidence:
                attach(range(i, i + altitude_window), IncidentType.ALTITUDE_INSTABILITY, Severity.MEDIUM, evidence)
    for i in range(len(states) - 5 + 1):
        evidence = detect_sustained_risk([s.get("risk", 0.0) for s in states[i:i + 5]])
        if evidence:
            attach(range(i, i + 5), IncidentType.HIGH_RISK_STATE, Severity.HIGH, evidence)


def detect_incidents(
    states: list[dict],
    mission_id: str,
    max_gap_ms: int | None = None,
    min_states: int | None = None,
) -> list[Incident]:
    """
    Run rule evaluation and collapse matches into bounded incidents.

    Args:
        states: Ordered list of state dicts (Phase 3 StateSnapshot format).
        mission_id: Mission identifier.
        max_gap_ms: Maximum gap between matches to merge (default from config).
        min_states: Minimum states for persistence (default from config).

    Returns:
        List of Incident objects, ordered by start_ms.
    """
    if max_gap_ms is None:
        max_gap_ms = settings.INCIDENT_MAX_GAP_MS
    if min_states is None:
        min_states = settings.INCIDENT_MIN_STATES

    # Step 1: Evaluate all states against deterministic rules
    matches_by_type: dict[IncidentType, list[RuleMatch]] = defaultdict(list)

    for state in states:
        state_matches = evaluate_state(state)
        for match in state_matches:
            matches_by_type[match.incident_type].append(match)

    # Step 1b: Run statistical detectors and inject additional matches
    _run_statistical_detection(states, matches_by_type)

    # Step 2: Collapse each type's matches into incidents
    incidents: list[Incident] = []

    for incident_type, matches in matches_by_type.items():
        # Sort by sequence to ensure deterministic ordering
        matches.sort(key=lambda m: m.sequence)

        # Group into runs based on gap threshold
        runs = _group_into_runs(matches, max_gap_ms)

        # Apply persistence threshold and create incidents
        for run in runs:
            run_min = min_states
            # Check if any match in this run is immediate
            for m in run:
                if _is_immediate(m) or (
                    incident_type == IncidentType.BATTERY_DEGRADATION
                    and m.severity in (Severity.HIGH, Severity.CRITICAL)
                ):
                    run_min = 1
                    break

            if len(run) >= run_min:
                incident = _collapse_run(run, mission_id, incident_type)
                incidents.append(incident)

    # Sort by start_ms for deterministic output
    incidents.sort(key=lambda inc: (inc.start_ms, inc.incident_type.value))
    return incidents


def _any_immediate(matches: list[RuleMatch]) -> bool:
    """Check if any match in the list is immediate."""
    return any(_is_immediate(m) for m in matches)


def _group_into_runs(
    matches: list[RuleMatch],
    max_gap_ms: int,
) -> list[list[RuleMatch]]:
    """
    Group sorted matches into runs based on gap threshold.

    Two consecutive matches are in the same run if the gap between
    their elapsed_ms values is <= max_gap_ms.
    """
    if not matches:
        return []

    runs: list[list[RuleMatch]] = [[matches[0]]]

    for match in matches[1:]:
        prev = runs[-1][-1]
        gap = match.elapsed_ms - prev.elapsed_ms
        if gap <= max_gap_ms:
            runs[-1].append(match)
        else:
            runs.append([match])

    return runs


def _collapse_run(
    run: list[RuleMatch],
    mission_id: str,
    incident_type: IncidentType,
) -> Incident:
    """
    Collapse a run of matches into a single bounded incident.

    Preserves:
    - Peak severity
    - Peak risk
    - All unique phases
    - Deduplicated evidence
    """
    first = run[0]
    last = run[-1]

    # Peak severity
    severity = run[0].severity
    for m in run[1:]:
        severity = _max_severity(severity, m.severity)

    # Peak risk
    peak_risk = max(m.risk for m in run)

    # Unique phases (ordered by first appearance)
    seen_phases: set[str] = set()
    phases: list[str] = []
    for m in run:
        if m.phase not in seen_phases:
            seen_phases.add(m.phase)
            phases.append(m.phase)

    # Deduplicated evidence (ordered by first appearance)
    seen_evidence: set[str] = set()
    evidence: list[str] = []
    for m in run:
        for e in m.evidence:
            if e not in seen_evidence:
                seen_evidence.add(e)
                evidence.append(e)

    incident_id = _generate_incident_id(
        mission_id, incident_type.value, first.sequence
    )

    return Incident(
        incident_id=incident_id,
        mission_id=mission_id,
        incident_type=incident_type,
        severity=severity,
        start_sequence=first.sequence,
        end_sequence=last.sequence,
        start_ms=first.elapsed_ms,
        end_ms=last.elapsed_ms,
        contributing_states=len(run),
        peak_risk=min(peak_risk, 1.0),
        phases=phases,
        evidence=evidence,
    )
