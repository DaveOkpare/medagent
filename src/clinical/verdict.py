"""Clinical evaluation payloads layered over the generic verdict contract."""

from pydantic import Field

from agentinstruct.agents import Verdict
from schema.rubrics import RubricVerdict


class ClinicalVerdict(Verdict):
    """A clinical ruling with trace-review and evaluation details."""

    reason: str
    rubric_verdicts: list[RubricVerdict] = Field(default_factory=list)
