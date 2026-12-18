# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""DTOs for /internal/evals/scores ingest API."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, Field

from elastic_evals.api.evaluators_models import Direction, EvaluatorKind
from elastic_evals.multi_turn.models import Transcript
from elastic_evals.types import BuildkiteMetadata


class Model(BaseModel):
    id: str
    family: str | None = None
    provider: str | None = None


# Kept for use in executor/client.py and documents.py — not sent directly to the API.
class RunMetadata(BaseModel):
    total_repetitions: int
    git_branch: str | None = None
    git_commit_sha: str | None = None


class Environment(BaseModel):
    hostname: str


class Ci(BaseModel):
    buildkite: BuildkiteMetadata | None = None


class IngestGit(BaseModel):
    branch: str | None = None
    commit_sha: str | None = None


class IngestMetadata(BaseModel):
    """Maps to the `metadata` object in the Kibana /internal/evals/scores request body."""

    total_repetitions: int
    hostname: str
    execution_id: str | None = None
    suite_id: str | None = None
    git: IngestGit | None = None
    ci: BuildkiteMetadata | None = None


class Dataset(BaseModel):
    id: str
    name: str


class IngestExample(BaseModel):
    id: str
    index: int
    dataset: Dataset
    input: dict[str, Any] | None = None


class IngestTask(BaseModel):
    repetition_index: int
    trace_id: str | None = None
    output: dict[str, Any] | None = None


class IngestEvaluator(BaseModel):
    name: str
    score: float | None = None
    label: str | None = None
    explanation: str | None = None
    metadata: dict[str, Any] | None = None
    trace_id: str | None = None
    kind: EvaluatorKind | None = None
    direction: Direction | None = None


class IngestScoreItem(BaseModel):
    example: IngestExample
    task: IngestTask
    evaluator: IngestEvaluator


class IngestExampleRef(BaseModel):
    id: str
    index: int
    dataset: Dataset


class IngestTurnTask(BaseModel):
    repetition_index: int


class IngestConversationRef(BaseModel):
    # The example's conversation id.
    key: str


class IngestTurnRef(BaseModel):
    id: str
    index: int
    trace_ids: Annotated[list[str], Field(max_length=50)] | None = None


class IngestTurnScore(BaseModel):
    """One turn's score, written to the turn-scores stream; the example score goes in `scores`."""

    example: IngestExampleRef
    task: IngestTurnTask
    conversation: IngestConversationRef
    turn: IngestTurnRef
    evaluator: IngestEvaluator


class IngestTranscriptTask(BaseModel):
    repetition_index: int
    trace_id: str | None = None


class IngestTranscript(BaseModel):
    """A multi-turn transcript, stored once per example and repetition."""

    example: IngestExampleRef
    task: IngestTranscriptTask
    transcript: Transcript


class IngestScoresRequest(BaseModel):
    experiment_id: str
    experiment_name: str | None = None
    task_model: Model
    evaluator_model: Model
    metadata: IngestMetadata
    scores: list[IngestScoreItem]
    # Per-turn values for drill-down, and transcripts that the scores of transcript runs point to.
    # Kibana accepts at most MAX_TURN_SCORES_PER_REQUEST and MAX_TRANSCRIPTS_PER_REQUEST per request.
    turn_scores: list[IngestTurnScore] | None = None
    transcripts: list[IngestTranscript] | None = None


class IngestScoresFailure(BaseModel):
    index: int
    status: int
    reason: str


class IngestWriteSummary(BaseModel):
    ingested: int
    conflicted: int
    failed: list[IngestScoresFailure]


class IngestScoresResponse(BaseModel):
    ingested: int
    conflicted: int
    failed: list[IngestScoresFailure]
    turn_scores: IngestWriteSummary | None = None
    transcripts: IngestWriteSummary | None = None
