"""Provider-neutral reasoning instructions and JSON schema."""

from .models import ReasoningAnalysis
from .prompts import SYSTEM_INSTRUCTION

REASONING_RESPONSE_SCHEMA = ReasoningAnalysis.model_json_schema()
