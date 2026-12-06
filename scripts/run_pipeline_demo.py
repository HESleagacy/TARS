"""Run an imported mission through the implemented advisory pipeline.

This client never connects to flight hardware or issues control commands.
Use --synthetic explicitly for generated test telemetry, not a PX4 flight.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent


def synthetic_mission(mission_id: str) -> dict[str, Any]:
    """Generate a clearly identified GPS-dropout test case."""
    start = datetime.now(timezone.utc)
    telemetry = []
    for index in range(60):
        dropout = 20 <= index < 35
        telemetry.append({
            "timestamp": (start + timedelta(seconds=index)).isoformat(),
            "position": {"latitude_deg": 47.3977, "longitude_deg": 8.5456,
                         "absolute_altitude_m": 508.0, "relative_altitude_m": 20.0},
            "velocity": {"north_m_s": 2.0, "east_m_s": 0.0, "down_m_s": 0.0},
            "battery": {"voltage_v": 12.0, "remaining_percent": 90.0 - index * 0.1},
            "gps": {"num_satellites": 0 if dropout else 12,
                    "fix_type": "NO_FIX" if dropout else "FIX_3D"},
            "attitude": {"roll_deg": 1.0, "pitch_deg": 0.0, "yaw_deg": 90.0},
            "flight_mode": "MISSION",
            "health": {
                "is_gyrometer_calibration_ok": True,
                "is_accelerometer_calibration_ok": True,
                "is_magnetometer_calibration_ok": True,
                "is_home_position_ok": True,
                "is_global_position_ok": not dropout,
            },
        })
    return {
        "mission_id": mission_id,
        "drone_id": "SYNTHETIC-DEMO-NOT-A-FLIGHT",
        "start_time": start.isoformat(),
        "end_time": (start + timedelta(seconds=59)).isoformat(),
        "mission_result": "SUCCESS",
        "faults_injected": [{
            "fault_type": "gps_block",
            "triggered_at": (start + timedelta(seconds=20)).isoformat(),
            "parameters": {"synthetic": True, "duration_s": 15},
            "description": "Synthetic fixture: GPS dropout encoded into telemetry; no simulator or hardware action.",
        }],
        "telemetry": telemetry,
    }


def run(mission_file: Path, synthetic: bool, max_analyses: int) -> Path:
    """Call each service and save an inspectable, credential-free run report."""
    config = dotenv_values(ROOT / ".env")
    key = config.get("TARS_API_KEY")
    if not key:
        raise RuntimeError("Configure TARS_API_KEY in .env first")
    mission_file = mission_file.resolve()
    relative = mission_file.relative_to((ROOT / "output").resolve())
    mission = json.loads(mission_file.read_text())
    mission_id = mission["mission_id"]
    report: dict[str, Any] = {
        "mission_id": mission_id,
        "source": "synthetic_fixture_not_a_flight" if synthetic else "mission_file",
        "input_file": str(mission_file.relative_to(ROOT)),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "steps": {},
        "limitations": ["Candidate knowledge is not validated knowledge; Phases 11 and 12 are not implemented."],
    }
    destination = ROOT / "output" / f"{mission_id}_pipeline_report.json"
    if destination.exists():
        raise RuntimeError("Refusing to overwrite an existing run report")

    with httpx.Client(headers={"X-API-Key": key}, timeout=120.0) as client:
        def request(port: int, method: str, path: str, payload: Any = None) -> dict:
            response = client.request(
                method, f"http://localhost:{port}{path}",
                **({"json": payload} if payload is not None else {}),
            )
            if response.status_code >= 400:
                raise RuntimeError(f"{method} port {port} {path}: HTTP {response.status_code}")
            return response.json()

        def record(name: str, value: Any) -> None:
            report["steps"][name] = value
            print(f"[complete] {name}", flush=True)

        try:
            record("import", request(8000, "POST", "/api/v1/missions/import", {
                "path": f"/app/output/{relative.as_posix()}", "overwrite": False,
            }))
            record("state", request(8002, "POST", f"/api/v1/state/process/{mission_id}", {}))
            record("detection", request(8003, "POST", f"/api/v1/incidents/process/{mission_id}", {}))
            incident_list = request(8003, "GET", f"/api/v1/incidents/{mission_id}")
            record("incidents", incident_list)
            incidents = incident_list["incidents"]
            # Navigation gives the known synthetic dropout the most direct test.
            ordered = sorted(incidents, key=lambda inc: inc["incident_type"] != "navigation_instability")
            analyses = []
            analysis_errors = []
            for incident in ordered[:max_analyses]:
                try:
                    analysis = request(
                        8004, "POST",
                        f"/api/v1/reasoning/analyze/{mission_id}/{incident['incident_id']}",
                        {"overwrite": False},
                    )
                    analyses.append(analysis)
                    print(f"  Groq: {analysis['root_cause']} (confidence={analysis['confidence']})", flush=True)
                    print(f"  Advice: {analysis['recommendation']}", flush=True)
                except RuntimeError as exc:
                    analysis_errors.append(str(exc))
                    print(f"[blocked] reasoning: {exc}", flush=True)
            record("reasoning", {"analyses": analyses, "errors": analysis_errors})
            record("memory", request(8005, "POST", f"/api/v1/memory/sync/{mission_id}", {
                "include_reasoning": True,
            }))
            record("outcomes", request(8005, "GET", f"/api/v1/memory/missions/{mission_id}/outcomes"))
            evaluations = []
            for analysis in analyses:
                if synthetic and analysis["incident_type"] == "navigation_instability":
                    # This label comes from the fixture generator, not the LLM.
                    request(8006, "POST", "/api/v1/evaluations/labels", {
                        "mission_id": mission_id, "incident_id": analysis["incident_id"],
                        "root_cause": "gps_signal_loss", "source": "synthetic_test_case",
                        "labeled_by": "synthetic_fixture_generator",
                    })
                evaluations.append(request(8006, "POST", "/api/v1/evaluations/evaluate", {
                    "mission_id": mission_id, "incident_id": analysis["incident_id"],
                    "reasoning_id": analysis["reasoning_id"],
                }))
            record("evaluations", evaluations)
            learning = request(8007, "POST", "/api/v1/learning/runs", {"mission_ids": [mission_id]})
            record("learning", learning)
            print(
                f"  Learning: {learning['status']}; proposed={learning['candidates_proposed']}; "
                f"evaluated_cases={learning['evaluated_cases_read']}", flush=True,
            )
            if not learning["candidate_ids"]:
                report["limitations"].append(
                    "One mission is insufficient for the default learning support/diversity thresholds; no thresholds were lowered."
                )
            report["status"] = "complete" if not analysis_errors else "partial"
        except (RuntimeError, httpx.RequestError) as exc:
            report["status"] = "failed"
            # Never persist a transport exception containing request headers/URLs.
            report["error"] = str(exc) if isinstance(exc, RuntimeError) else "Service connection failed"
            print(f"[blocked] pipeline: {report['error']}", flush=True)
        finally:
            report["completed_at"] = datetime.now(timezone.utc).isoformat()
            with destination.open("x") as stream:
                json.dump(report, stream, indent=2)
            print(f"Report: {destination.relative_to(ROOT)}", flush=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--mission-file", type=Path)
    group.add_argument("--synthetic", action="store_true")
    parser.add_argument("--max-analyses", type=int, default=1, choices=range(1, 4))
    args = parser.parse_args()
    if args.synthetic:
        mission_id = "synthetic_demo_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = ROOT / "output" / f"{mission_id}.json"
        with path.open("x") as stream:
            json.dump(synthetic_mission(mission_id), stream, indent=2)
    else:
        path = args.mission_file
    run(path, args.synthetic, args.max_analyses)


if __name__ == "__main__":
    main()
