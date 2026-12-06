"""Scope evidence identities to candidates and persist comparison context.

Revision ID: 011
Revises: 010
"""

from alembic import op
import sqlalchemy as sa

revision = "011"
down_revision = "010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("candidate_evidence_pkey", "candidate_evidence", type_="primary")
    op.create_primary_key("candidate_evidence_pkey", "candidate_evidence", ["candidate_id", "evidence_id"])
    # Existing rows intentionally remain unclassified rather than inventing context.
    for name in ("incident_type", "severity", "predicted_root_cause", "predicted_mitigation", "root_cause_family"):
        op.add_column("evaluation_results", sa.Column(name, sa.String(), nullable=True))
    op.create_index("ix_evaluation_context", "evaluation_results", ["incident_type", "severity"])


def downgrade() -> None:
    # Downgrade cannot safely reintroduce global evidence uniqueness once shared.
    raise RuntimeError("011 is data-preserving forward-only; restore a pre-upgrade backup to downgrade")
