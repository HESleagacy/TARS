"""Execute production repository SQL against an isolated in-memory SQL database.

This catches shared evidence identities and rollback behavior without replacing
the repository with a dictionary fake. PostgreSQL migration SQL is checked
separately; SQLite is not a substitute for a target-PostgreSQL smoke test.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session

from tars.phase10.models import CandidateKnowledge, CandidateType, LearningEvidence, LearningRunRequest
from tars.phase10.pattern_miner import PatternGroup
from tars.phase10.repository import LearningRepository
from tars.phase10.service import LearningService
from tars.phase9.ground_truth import GroundTruthLoader
from tars.phase9.models import EvaluationRequest
from tars.phase9.models import EvaluationResult
from tars.phase9.repository import EvaluationRepository
from tars.phase9.service import EvaluationService


class SessionAdapter:
    """Async-shaped adapter executing actual SQL through a synchronous test DB."""

    def __init__(self, session):
        self.session = session
        self.fail_metric_once = False
        self.rollbacks = 0

    async def execute(self, statement, params=None):
        if self.fail_metric_once and "INSERT INTO evaluation_metrics" in str(statement):
            self.fail_metric_once = False
            raise sa.exc.IntegrityError("injected metric constraint failure", {}, None)
        return self.session.execute(statement, params or {})

    async def commit(self):
        self.session.commit()

    async def rollback(self):
        self.rollbacks += 1
        self.session.rollback()


@pytest.fixture
def sql_session():
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()

    def create_table(name, *elements):
        elements = list(elements)
        for element in elements:
            if isinstance(element, sa.Column) and isinstance(element.type, JSONB):
                element.type = sa.JSON()
        if name == "candidate_evidence":
            # Final schema after 011; offline migration test verifies its DDL.
            elements = [item for item in elements if not isinstance(item, sa.PrimaryKeyConstraint)]
            elements.append(sa.PrimaryKeyConstraint("candidate_id", "evidence_id"))
        sa.Table(name, metadata, *elements)

    operations = SimpleNamespace(
        create_table=create_table, create_index=lambda *a, **k: None,
        execute=lambda sql: None,
        add_column=lambda table, column: metadata.tables[table].append_column(column),
        drop_constraint=lambda *a, **k: None, create_primary_key=lambda *a, **k: None,
    )
    for filename in (
        "009_create_phase9_evaluation_tables.py", "010_create_phase10_learning_tables.py",
        "011_evidence_and_evaluation_context.py",
    ):
        spec = importlib.util.spec_from_file_location("migration", Path("migrations/versions") / filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.op = operations
        module.upgrade()
    metadata.create_all(engine)
    with Session(engine) as session:
        yield SessionAdapter(session)
    engine.dispose()


@pytest.mark.asyncio
async def test_same_evidence_can_support_multiple_candidates(sql_session):
    repo = LearningRepository(sql_session)
    evidence = LearningEvidence(evidence_id="shared-evidence", mission_id="m", evaluation_id="eval1")
    for name, kind in (("root", CandidateType.ROOT_CAUSE_PATTERN), ("mitigation", CandidateType.MITIGATION_EFFECTIVENESS)):
        await repo.upsert_candidate(CandidateKnowledge(
            candidate_id=name, candidate_type=kind, statement="Association only.",
            learning_version="regression", dedupe_key=name,
        ), [evidence])
    result = await sql_session.execute(sa.text("SELECT COUNT(*) FROM candidate_evidence WHERE evidence_id = 'shared-evidence'"))
    assert result.scalar() == 2
    for candidate in ("root", "mitigation"):
        stored, total = await repo.get_evidence(candidate)
        assert total == 1
        assert stored[0].evidence_id == "shared-evidence"


@pytest.mark.asyncio
async def test_failed_candidate_does_not_poison_later_candidates_or_run(sql_session):
    repo = LearningRepository(sql_session)
    evidence = LearningEvidence(evidence_id="shared", mission_id="m")
    patterns = [PatternGroup(
        candidate_type=CandidateType.ROOT_CAUSE_PATTERN, group_key=f"group{i}",
        support_items=[evidence], all_items=[evidence],
    ) for i in range(3)]
    service = LearningService(
        repo, SimpleNamespace(load_evidence=AsyncMock(return_value=([evidence], []))),
        pattern_miner=SimpleNamespace(mine_patterns=lambda *a, **k: (patterns, [])),
        scorer=SimpleNamespace(score=lambda pattern: 1.0),
    )
    # Trigger a real primary-key violation after one committed candidate.
    candidates = iter([CandidateKnowledge(
        candidate_id=name, candidate_type=CandidateType.ROOT_CAUSE_PATTERN,
        statement="Association only.", dedupe_key=f"key{i}", learning_version="test",
    ) for i, name in enumerate(("duplicate", "duplicate", "survives"))])
    service._build_candidate = lambda *a: next(candidates)
    result = await service.run_learning(LearningRunRequest())
    assert result.candidates_proposed == 2
    assert result.warnings
    assert sql_session.rollbacks == 1
    assert await repo.get_candidate("survives") is not None
    assert (await repo.get_run(result.run_id)).status.value == "complete"


@pytest.mark.asyncio
async def test_batch_rolls_back_failed_item_and_saves_next(sql_session):
    repo = EvaluationRepository(sql_session)
    service = EvaluationService(repo, GroundTruthLoader())
    sql_session.fail_metric_once = True
    response = await service.evaluate_batch([
        EvaluationRequest(mission_id="failed-item"), EvaluationRequest(mission_id="good-item"),
    ])
    assert (response.failed, response.succeeded) == (1, 1)
    assert sql_session.rollbacks >= 1
    rows = (await sql_session.execute(sa.text("SELECT mission_id FROM evaluation_results"))).all()
    assert [row[0] for row in rows] == ["good-item"]


@pytest.mark.asyncio
async def test_similar_query_filters_context_and_recent_endpoint_is_real(sql_session):
    import httpx
    from tars.phase9.api import app
    from tars.phase9.database import get_session
    repo = EvaluationRepository(sql_session)
    for index, (kind, severity) in enumerate((
        ("navigation_instability", "high"), ("navigation_instability", "low"),
        ("battery_degradation", "high"), ("navigation_instability", "high"),
    )):
        await repo.save_evaluation(EvaluationResult(
            evaluation_id=f"eval{index}", mission_id=f"m{index}", incident_id=f"inc{index}",
            reasoning_id=f"r{index}", evaluator_version="regression",
            incident_type=kind, severity=severity, predicted_root_cause="gps_interference",
            predicted_mitigation="increase_monitoring", root_cause_family="navigation",
        ))
    similar = await repo.get_similar_evaluations(
        "navigation_instability", "high", "navigation", exclude_incident_id="inc0",
    )
    assert [row["evaluation_id"] for row in similar] == ["eval3"]
    assert similar[0]["root_cause"] == "gps_interference"

    async def session_override():
        yield sql_session
    app.dependency_overrides[get_session] = session_override
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/v1/evaluations/recent?limit=2")
        assert response.status_code == 200
        evaluations = response.json()["evaluations"]
        assert len(evaluations) == 2
        assert evaluations[0]["evaluation_id"] == "eval3"
        assert evaluations[0]["incident_type"] == "navigation_instability"
    finally:
        app.dependency_overrides.pop(get_session, None)


def test_postgres_migration_preserves_data_and_scopes_evidence():
    from io import StringIO
    from alembic import command
    from alembic.config import Config
    output = StringIO()
    config = Config("alembic.ini", output_buffer=output)
    command.upgrade(config, "head", sql=True)
    sql = output.getvalue()
    assert "PRIMARY KEY (candidate_id, evidence_id)" in sql
    upgrade = sql.split("-- Running upgrade 010 -> 011")[1]
    assert "DROP TABLE" not in upgrade
    assert "ADD COLUMN predicted_root_cause" in upgrade
