# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""DTOs for Kibana evaluator APIs."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from elastic_evals.api.constants import MAX_EVALUATORS_PER_REQUEST
from elastic_evals.multi_turn.models import EvaluatorScope, EvaluatorScopeConfig, MultiTurnId, Transcript

EvaluatorKind = Literal["llm", "code"]
Direction = Literal["maximize", "minimize", "neutral"]
EvaluationMode = Literal["single-turn", "multi-turn"]
InstrumentationProfile = Literal[
    "elastic-inference",
    "otel-genai-events",
    "otel-genai-attributes",
    "claude-code",
]
EvidenceStatus = Literal["found", "not_found", "content_redacted"]
EvaluationResultStatus = Literal["ok", "error"]
EvaluationErrorCode = Literal["evidence_unmet"]


class EvaluatorDefinition(BaseModel):
    name: str
    version: str
    kind: EvaluatorKind
    description: str
    reference_data_schema: dict[str, Any] | None = None
    evidence_schema: dict[str, Any] | None = None


class ListEvaluatorsResponse(BaseModel):
    evaluators: list[EvaluatorDefinition]


class ResolveInstrumentationRequest(BaseModel):
    trace_id: str


class EvidenceProbe(BaseModel):
    status: EvidenceStatus
    field: str | None = None
    sample: str | None = None


class ProfileEvidence(BaseModel):
    user_query: EvidenceProbe
    agent_response: EvidenceProbe
    tool_calls: EvidenceProbe


class InstrumentationProfileResult(BaseModel):
    profile: str
    evidence: ProfileEvidence


class RecommendedInstrumentation(BaseModel):
    profile: str


class ResolveInstrumentationResponse(BaseModel):
    profiles: list[InstrumentationProfileResult]
    recommended_instrumentation: RecommendedInstrumentation | None


class EvaluationTrace(BaseModel):
    trace_id: str
    reference_data: dict[str, Any] | None = None


class EvaluationInstrumentation(BaseModel):
    profile: InstrumentationProfile = "elastic-inference"


class EvaluationSubject(BaseModel):
    mode: EvaluationMode = "single-turn"
    traces: Annotated[list[EvaluationTrace], Field(min_length=1, max_length=1)]
    instrumentation: EvaluationInstrumentation | None = None


class MultiTurnEvaluationSubjectTurn(BaseModel):
    turn_id: MultiTurnId
    conversation_id: MultiTurnId
    trace_ids: Annotated[list[str], Field(min_length=1, max_length=20)]
    # Reference data for this turn, such as its expected answer.
    reference_data: dict[str, Any] | None = None


class MultiTurnEvaluationSubject(BaseModel):
    """A multi-turn conversation to grade: its turns in order, each with its traces.

    The scope decides which turns each evaluator grades; when omitted, each evaluator grades
    at its default scope. A turn's own `reference_data.expected` takes precedence over the
    example's `reference_data` for that turn.
    """

    mode: Literal["multi-turn"] = "multi-turn"
    turns: Annotated[list[MultiTurnEvaluationSubjectTurn], Field(min_length=1, max_length=200)]
    reference_data: dict[str, Any] | None = None
    scope: EvaluatorScopeConfig | None = None
    transcript: Transcript | None = None
    instrumentation: EvaluationInstrumentation | None = None


class ValidateEvaluatorConfig(BaseModel):
    name: str
    version: str | None = None


class EvaluateEvaluatorConfig(ValidateEvaluatorConfig):
    connector_id: str | None = None


class ValidateEvaluatorsRequest(BaseModel):
    subject: EvaluationSubject
    evaluators: Annotated[
        list[ValidateEvaluatorConfig],
        Field(min_length=1, max_length=MAX_EVALUATORS_PER_REQUEST),
    ]


class EvaluateRequest(BaseModel):
    subject: EvaluationSubject | MultiTurnEvaluationSubject
    evaluators: Annotated[
        list[EvaluateEvaluatorConfig],
        Field(min_length=1, max_length=MAX_EVALUATORS_PER_REQUEST),
    ]


class EvaluatorIdentity(BaseModel):
    name: str
    version: str
    kind: EvaluatorKind
    direction: Direction | None = None


class EvaluatorScore(BaseModel):
    name: str
    score: float | None = None
    label: str | None = None
    explanation: str | None = None
    metadata: dict[str, Any] | None = None
    direction: Direction | None = None


class EvaluatorError(BaseModel):
    code: EvaluationErrorCode | None = None
    message: str


class EvaluateResultScope(BaseModel):
    """What a multi-turn subject was graded at, and the name its scores are stored under."""

    scope: EvaluatorScope
    combine: Literal["mean", "min", "sum"] | None = None
    turn_ids: list[str] | None = None
    name: str


class EvaluateResultTurn(BaseModel):
    turn_id: str
    conversation_id: str
    turn_index: int
    status: EvaluationResultStatus
    scores: list[EvaluatorScore] | None = None
    error: EvaluatorError | None = None


class EvaluateResult(BaseModel):
    status: EvaluationResultStatus
    evaluator: EvaluatorIdentity
    scores: list[EvaluatorScore] | None = None
    error: EvaluatorError | None = None
    # Multi-turn subjects only: the scope graded at, and each graded turn's result when graded
    # per turn or summed (`scores` then holds the combined values).
    scope: EvaluateResultScope | None = None
    turns: list[EvaluateResultTurn] | None = None


class EvaluateResponse(BaseModel):
    results: list[EvaluateResult]


class ValidateEvaluatorResult(BaseModel):
    name: str
    version: str
    ready: bool
    unmet: list[str]
    remediation: str | None = None


class ValidateEvaluatorsResponse(BaseModel):
    evaluators: list[ValidateEvaluatorResult]
