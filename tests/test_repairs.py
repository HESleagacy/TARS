"""Regression tests for real boundaries; no flight hardware or live LLM required."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from tars.common.security import secure_app, redact_secrets, RedactingFilter
from tars.phase5.config import settings as reasoning_settings
from tars.phase5.models import ReasoningAnalysis
from tars.phase5.provider import GroqReasoningProvider
from tars.phase5.service import ReasoningService
from tars.phase9.evaluator import Evaluator
from tars.phase9.ground_truth import GroundTruthLoader, GroundTruthResult
from tars.phase9.models import GroundTruthLabel, GroundTruthSource
from tars.phase10.evidence_loader import EvidenceLoader
from tars.phase10.models import LearningEvidence
from tars.phase10.pattern_miner import PatternMiner
from tars.phase8.models import TraceSearchRequest
from tars.phase8.phoenix_client import PhoenixTraceClient


ANALYSIS = {
    "root_cause": "gps_interference", "confidence": 0.8,
    "recommendation": "consider switching to visual odometry",
    "rationale": "GPS quality degraded", "contributing_factors": ["low satellites"],
    "uncertainties": ["interference source unknown"],
}


def test_migrations_explicitly_use_installed_psycopg2_driver(monkeypatch):
    from sqlalchemy.engine import make_url
    from tars.phase2.config import settings
    monkeypatch.setattr(settings, "DATABASE_URL", "postgresql+asyncpg://test:encoded%25value@db/tars")
    url = make_url(settings.DATABASE_URL_SYNC)
    assert url.drivername == "postgresql+psycopg2"
    assert url.password == "encoded%value"


@pytest.mark.asyncio
async def test_auth_fails_closed_and_accepts_key(monkeypatch):
    app = FastAPI()
    secure_app(app)

    @app.get("/private")
    async def private():
        return {"ok": True}

    @app.get("/health")
    async def health():
        return {"ok": True}

    monkeypatch.setenv("TARS_REQUIRE_AUTH", "true")
    monkeypatch.delenv("TARS_API_KEY", raising=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/private")).status_code == 503
        assert (await client.get("/health")).status_code == 200
        monkeypatch.setenv("TARS_API_KEY", "regression-private-key")
        assert (await client.get("/private")).status_code == 401
        assert (await client.get("/private", headers={"X-API-Key": "wrong"})).status_code == 401
        assert (await client.get("/private", headers={"X-API-Key": "regression-private-key"})).status_code == 200


def test_logs_redact_url_credentials_and_configured_secrets(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk-regression-value")
    record = logging.LogRecord("test", 20, "", 1, "%s %s", (
        "postgresql+asyncpg://user:private-value@db/tars",
        'gsk-regression-value {"password": "also-private"}',
    ), None)
    RedactingFilter().filter(record)
    assert "private-value" not in record.getMessage()
    assert "also-private" not in record.getMessage()
    assert "gsk-regression-value" not in record.getMessage()
    assert "Bearer hidden" not in redact_secrets("Authorization: Bearer hidden")
    assert "hidden" not in redact_secrets("Authorization: Bearer hidden")


def test_trace_export_redacts_attributes_events_and_status(monkeypatch):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import Status, StatusCode
    from tars.phase6.tracing import RedactingExporter
    monkeypatch.setenv("GROQ_API_KEY", "sensitive-groq-key")
    sink = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(RedactingExporter(sink)))
    with provider.get_tracer("regression").start_as_current_span("test") as span:
        span.set_attribute("input.value", "api_key=sensitive-groq-key")
        span.add_event("failure", {"exception.message": "postgresql://user:private@db/tars"})
        span.set_status(Status(StatusCode.ERROR, "sensitive-groq-key"))
    exported = sink.get_finished_spans()[0]
    assert "sensitive-groq-key" not in str(exported.attributes)
    assert "private" not in str(exported.events[0].attributes)
    assert "sensitive-groq-key" not in exported.status.description
    provider.shutdown()


@pytest.mark.asyncio
async def test_groq_json_contract_and_context_delivery(monkeypatch):
    monkeypatch.setattr(reasoning_settings, "GROQ_API_KEY", "test-key")
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(ANALYSIS)}, "finish_reason": "stop"}]})

    provider = GroqReasoningProvider(transport=httpx.MockTransport(respond))
    result = await provider.analyze({"incident_type": "navigation_instability"}, prompt="prior context regression")
    assert result.root_cause == "gps_interference"
    payload = json.loads(requests[0].content)
    assert requests[0].headers["Authorization"] == "Bearer test-key"
    assert payload["messages"][1]["content"] == "prior context regression"
    assert payload["response_format"]["type"] == "json_object"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 429, 500])
async def test_groq_errors_do_not_expose_response_or_key(monkeypatch, status):
    monkeypatch.setattr(reasoning_settings, "GROQ_API_KEY", "private-key")
    provider = GroqReasoningProvider(transport=httpx.MockTransport(
        lambda request: httpx.Response(status, text="private-key sensitive diagnostic")
    ))
    with pytest.raises(RuntimeError) as caught:
        await provider.analyze({})
    assert "private-key" not in str(caught.value)
    assert str(status) in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["not json", "{}", json.dumps({**ANALYSIS, "recommendation": "land the drone"})])
async def test_groq_rejects_invalid_or_control_output(monkeypatch, content):
    monkeypatch.setattr(reasoning_settings, "GROQ_API_KEY", "test-key")
    provider = GroqReasoningProvider(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
    ))
    with pytest.raises(ValueError):
        await provider.analyze({})


@pytest.mark.asyncio
async def test_reasoning_service_passes_built_history_to_provider():
    provider = SimpleNamespace(model_name="groq-test", analyze=AsyncMock(return_value=ReasoningAnalysis(**ANALYSIS)))
    service = ReasoningService(AsyncMock(), SimpleNamespace(get_incident=AsyncMock(return_value={
        "incident_type": "navigation_instability", "severity": "high",
    })), provider)
    context = SimpleNamespace(traces_consulted=["trace1"], summary=["HISTORY_MARKER"], limitations=[])
    metadata = SimpleNamespace(introspection_used=True, introspection_trace_ids=["trace1"], introspection_summary="history")
    service._run_introspection = AsyncMock(return_value=(context, metadata))
    await service.analyze_incident("m", "inc_opaque", use_introspection=True)
    assert "HISTORY_MARKER" in provider.analyze.call_args.kwargs["prompt"]


@pytest.mark.asyncio
async def test_ground_truth_never_uses_predicted_root_cause():
    memory = {
        "root_causes": [{"classification": "model_guess", "source_phase": "phase5"}],
        "outcomes": [{"status": "recovered"}], "applied_mitigations": [],
    }
    loader = GroundTruthLoader(phase7_client=SimpleNamespace(get_incident_memory=AsyncMock(return_value=memory)))
    truth = await loader.resolve("m", "inc_opaque")
    assert truth.label.root_cause is None
    assert Evaluator().score_root_cause({"root_cause": "model_guess"}, truth).score is None


@pytest.mark.asyncio
async def test_sync_status_is_not_a_mission_outcome():
    loader = GroundTruthLoader(phase7_client=SimpleNamespace(
        get_mission_outcomes=AsyncMock(return_value={"status": "complete"})
    ))
    assert not (await loader.resolve("m")).has_evidence


@pytest.mark.asyncio
async def test_real_mission_outcome_is_used():
    loader = GroundTruthLoader(phase7_client=SimpleNamespace(
        get_mission_outcomes=AsyncMock(return_value={"outcomes": [{"status": "failed"}]})
    ))
    result = await loader.resolve("m")
    assert result.label.outcome == "failed"


@pytest.mark.parametrize("recommendation", [
    "Do not switch to visual odometry", "Never switch to visual odometry",
    "Avoid switching to visual odometry", "Don't switch to visual odometry",
])
def test_negation_does_not_get_full_recommendation_credit(recommendation):
    truth = GroundTruthResult(
        GroundTruthLabel(root_cause="gps_interference", preferred_mitigation="switch_to_visual_odometry",
                         source=GroundTruthSource.OPERATOR_LABEL),
        "operator_label", True,
    )
    assert Evaluator().score_recommendation({"recommendation": recommendation}, truth).score == 0


def test_consistency_compares_actual_predictions_not_historical_scores():
    evaluator = Evaluator()
    reasoning = {"root_cause": "gps_interference", "recommendation": "increase_monitoring"}
    history = [{"root_cause": "power_instability", "recommendation": "conserve_battery", "root_cause_score": 1.0}] * 5
    assert evaluator.score_consistency(reasoning, history).score == 0
    assert evaluator.score_consistency(reasoning, [{"root_cause_score": 1.0}] * 5).score is None
    assert evaluator.score_consistency(reasoning, [reasoning] * 5).score == 1


@pytest.mark.asyncio
async def test_incident_family_uses_explicit_type_with_opaque_ids():
    phase9 = SimpleNamespace(list_all_evaluations=AsyncMock(return_value=[
        {"evaluation_id": "e1", "mission_id": "m", "incident_id": "inc_aabb", "incident_type": "navigation_instability"},
        {"evaluation_id": "e2", "mission_id": "m", "incident_id": "inc_ccdd", "incident_type": "battery_degradation"},
    ]))
    evidence, _ = await EvidenceLoader(phase9_client=phase9).load_evidence(incident_family="navigation_instability")
    assert [item.evaluation_id for item in evidence] == ["e1"]
    assert PatternMiner()._infer_incident_family(evidence[0]) == "navigation_instability"
    assert PatternMiner()._infer_incident_family(LearningEvidence(evidence_id="e3", mission_id="m", incident_id="inc_xyz")) == "unknown"


def test_graphql_strings_are_escaped():
    dangerous = 'value" } } mutation { change } #\n\\'
    client = PhoenixTraceClient()
    query = client._build_search_query(TraceSearchRequest(mission_id=dangerous, from_time=dangerous))
    assert json.dumps(dangerous) in query
    assert dangerous not in query
    assert json.dumps(dangerous) in client._build_trace_query(dangerous)


@pytest.mark.asyncio
async def test_learning_discovery_uses_http_and_propagates_failures(monkeypatch):
    from tars.phase10.adapters.phase9_client import Phase9Client, Phase9ClientError
    client = Phase9Client()
    client._get = AsyncMock(return_value={"evaluations": [{"evaluation_id": "eval_real"}]})
    assert (await client.list_all_evaluations())[0]["evaluation_id"] == "eval_real"
    assert client._get.call_args.args[0] == "/api/v1/evaluations/recent"
    client._get = AsyncMock(side_effect=Phase9ClientError("unavailable"))
    with pytest.raises(Phase9ClientError):
        await client.list_all_evaluations()


@pytest.mark.asyncio
async def test_import_restricts_path_size_and_diagnostics(tmp_path, monkeypatch):
    from tars.phase2.importer import import_mission, ImportError
    from tars.phase2.config import settings
    root = tmp_path / "output"
    root.mkdir()
    monkeypatch.setattr(settings, "OUTPUT_DIR", str(root))
    monkeypatch.setattr(settings, "IMPORT_MAX_BYTES", 32)
    outside = tmp_path / "private.json"
    outside.write_text('{"password":"sensitive"}')
    (root / "escape.json").symlink_to(outside)
    for path in (outside, root / "escape.json"):
        with pytest.raises(ImportError, match="inside OUTPUT_DIR"):
            await import_mission(None, str(path))
    large = root / "large.json"
    large.write_text("x" * 33)
    with pytest.raises(ImportError, match="IMPORT_MAX_BYTES"):
        await import_mission(None, str(large))
    bad = root / "invalid.json"
    bad.write_text('{"password":"sensitive"}')
    with pytest.raises(ImportError) as caught:
        await import_mission(None, str(bad))
    assert "sensitive" not in str(caught.value)


@pytest.mark.asyncio
async def test_partial_state_and_failed_fetch_preserve_existing_data():
    from tars.phase3.service import StateService
    store = AsyncMock()
    replay = SimpleNamespace(fetch_replay=AsyncMock(return_value=SimpleNamespace(frames=[])))
    await StateService(store, replay).process_mission("m", from_ms=100, to_ms=200)
    store.clear_mission_state.assert_not_called()
    store.set_current_state.assert_not_called()
    store.replace_states.assert_awaited_once_with("m", [], 100, 200, True)
    store.reset_mock()
    replay.fetch_replay.side_effect = RuntimeError("upstream outage")
    with pytest.raises(RuntimeError):
        await StateService(store, replay).process_mission("m")
    store.clear_mission_state.assert_not_called()
    store.replace_states.assert_not_called()


@pytest.mark.asyncio
async def test_pagination_preserves_equal_timestamp_samples(monkeypatch):
    from tars.phase4.state_client import StateClient
    pages = [[{"sequence": i, "elapsed_ms": 100} for i in range(2)],
             [{"sequence": 2, "elapsed_ms": 100}], []]
    fake_client = AsyncMock()
    fake_client.__aenter__.return_value = fake_client
    responses = []
    for page in pages:
        response = httpx.Response(200, json={"states": page}, request=httpx.Request("GET", "http://test"))
        responses.append(response)
    fake_client.get.side_effect = responses
    monkeypatch.setattr("tars.phase4.state_client.httpx.AsyncClient", lambda **kwargs: fake_client)
    result = await StateClient().get_timeline("m", page_size=2)
    assert [state["sequence"] for state in result["states"]] == [0, 1, 2]
    assert fake_client.get.call_args_list[1].kwargs["params"]["offset"] == 2


def test_statistical_battery_boundaries_are_at_anomaly():
    from tars.phase4.detector import detect_incidents
    states = [{
        "sequence": i, "elapsed_ms": i * 1000, "phase": "cruise", "risk": 0,
        "metrics": {"battery_percent": 95 if i < 10 else 80, "relative_altitude_m": 20},
        "signals": {}, "health": "nominal",
    } for i in range(15)]
    battery = [inc for inc in detect_incidents(states, "m") if inc.incident_type.value == "battery_degradation"]
    assert len(battery) == 1
    assert battery[0].start_sequence == 9
    assert battery[0].end_sequence == 10


def test_immediate_match_only_lowers_its_own_run_threshold():
    from tars.phase4.detector import detect_incidents
    states = [{
        "sequence": i, "elapsed_ms": i * 10000, "phase": "cruise", "risk": risk,
        "metrics": {"battery_percent": 95, "relative_altitude_m": 20},
        "signals": {}, "health": "nominal",
    } for i, risk in enumerate((0.65, 0.9))]
    incidents = [item for item in detect_incidents(states, "m", min_states=3)
                 if item.incident_type.value == "high_risk_state"]
    assert len(incidents) == 1
    assert incidents[0].start_sequence == 1


@pytest.mark.asyncio
async def test_real_repositories_expose_transaction_recovery():
    from tars.phase9.repository import EvaluationRepository
    from tars.phase10.repository import LearningRepository
    session = AsyncMock()
    await EvaluationRepository(session).recover()
    await LearningRepository(session).recover()
    assert session.rollback.await_count == 2
