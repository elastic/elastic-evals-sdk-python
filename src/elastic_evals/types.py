# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Shared Pydantic types for elastic-evals."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, TypeAlias, TypeVar

from pydantic import BaseModel

if TYPE_CHECKING:
    from elastic_evals.multi_turn.models import EvaluatorScopeConfig, RunKey, Transcript

TInput = TypeVar("TInput", bound=dict[str, Any])
TExpected = TypeVar("TExpected")
TMetadata = TypeVar("TMetadata", bound=dict[str, Any] | None)
TTaskOutput = TypeVar("TTaskOutput")
TExample = TypeVar("TExample", bound="Example")

TaskOutput: TypeAlias = Any
Direction: TypeAlias = Literal["maximize", "minimize", "neutral"]
EvaluatorKind: TypeAlias = Literal["llm", "code"]


def check_kind(kind: EvaluatorKind) -> EvaluatorKind:
    if kind not in ("llm", "code"):
        raise ValueError(f'kind must be "llm" or "code", got "{kind}"')
    return kind


class _EvaluationScope:
    pass


class Example(BaseModel, Generic[TInput, TExpected, TMetadata]):
    input: TInput
    output: TExpected | None = None
    metadata: TMetadata | None = None


class ExampleWithId(Example[TInput, TExpected, TMetadata], Generic[TInput, TExpected, TMetadata]):
    id: str


class EvaluationDataset(BaseModel, Generic[TExample]):
    """User-provided dataset definition used by the runner.

    During `run_experiment`, the client's `DatasetStore` turns this into `ExampleWithId`
    instances and the task callable receives those. With the default Kibana store the
    examples are upserted and re-fetched, so ids come from the server and only dict-shaped
    `output`/`metadata` survive. With `InMemoryDatasetStore` the examples pass through
    unchanged and ids are derived from each example's content.
    """

    name: str
    description: str
    examples: list[TExample]
    metadata: dict[str, Any] | None = None


class EvaluationDatasetWithId(EvaluationDataset[TExample], Generic[TExample]):
    id: str


class EvaluationResult(BaseModel):
    score: float | None = None
    label: str | None = None
    explanation: str | None = None
    reasoning: str | None = None
    details: Any | None = None
    metadata: dict[str, Any] | None = None
    # Overrides the evaluator's `direction` for this score.
    direction: Direction | None = None


@dataclass(frozen=True)
class EvaluatorParams(Generic[TInput, TExpected, TMetadata, TTaskOutput]):
    input: TInput
    output: TTaskOutput
    expected: TExpected | None
    metadata: TMetadata
    trace_id: str | None = None
    _evaluation_scope: object = field(default_factory=_EvaluationScope, compare=False, repr=False)


class TurnEvaluationResult(BaseModel):
    """One turn's result of an evaluator graded per turn or summed over turns."""

    conversation_id: str
    turn_id: str
    turn_index: int
    trace_ids: list[str]
    result: EvaluationResult


@dataclass(frozen=True)
class TranscriptEvaluatorParams(Generic[TInput, TExpected, TMetadata]):
    """What an evaluator that grades a whole transcript in one call receives."""

    input: TInput
    transcript: Transcript
    # The example's expected output as the dataset has it.
    expected: TExpected | None
    metadata: TMetadata
    scope: EvaluatorScopeConfig
    _evaluation_scope: object = field(default_factory=_EvaluationScope, compare=False, repr=False)


@dataclass(frozen=True)
class TranscriptEvaluation:
    result: EvaluationResult
    turn_results: list[TurnEvaluationResult] | None = None


class Evaluator(Protocol, Generic[TInput, TExpected, TMetadata, TTaskOutput]):
    """An evaluator may also set `direction: Direction | None`; it is read when present.

    For multi-turn transcripts it may also set `default_scope: EvaluatorScope` (what it grades
    by default, `final_turn` when absent), `scope: EvaluatorScopeConfig` (an override set by
    `with_scope`), and `evaluate_transcript(params: TranscriptEvaluatorParams) ->
    TranscriptEvaluation` to grade the whole transcript in one call and apply the scope itself.
    """

    name: str
    kind: EvaluatorKind

    async def evaluate(
        self, params: EvaluatorParams[TInput, TExpected, TMetadata, TTaskOutput]
    ) -> EvaluationResult: ...


class RunData(BaseModel):
    example_index: int
    repetition: int
    input: dict[str, Any]
    expected: Any | None
    metadata: dict[str, Any] | None
    output: Any
    trace_id: str | None = None


class EvaluationRun(BaseModel):
    name: str
    result: EvaluationResult | None = None
    example_index: int | None = None
    repetition_index: int | None = None
    experiment_run_id: str | None = None
    trace_id: str | None = None
    example_id: str | None = None
    kind: EvaluatorKind | None = None
    direction: Direction | None = None
    # The individual turn results combined into `result`, for evaluators graded per turn or summed.
    turn_results: list[TurnEvaluationResult] | None = None


@dataclass(frozen=True)
class ExperimentTaskContext:
    """Where a task run sits in the experiment; passed to tasks that accept a second argument."""

    example_index: int
    repetition: int
    # Identifies this run, so suites can isolate the state concurrent runs write.
    run_key: RunKey


class RanExperiment(BaseModel):
    id: str
    dataset_id: str
    dataset_name: str
    dataset_description: str | None = None
    runs: dict[str, RunData]
    evaluation_runs: list[EvaluationRun]
    experiment_metadata: dict[str, Any] | None = None


class BuildkiteMetadata(BaseModel):
    build_id: str | None = None
    job_id: str | None = None
    build_url: str | None = None
    pipeline_slug: str | None = None
    pull_request: str | None = None
    branch: str | None = None
    commit: str | None = None


@dataclass(frozen=True)
class RunContext:
    """Run-level facts shared by every example result of one `run_experiment` call."""

    run_id: str
    experiment_id: str
    experiment_name: str | None
    suite_id: str | None
    dataset_id: str
    dataset_name: str
    repetitions: int
    hostname: str
    model: dict[str, Any] | None = None
    connector_id: str | None = None
    evaluator_connector_id: str | None = None
    git_branch: str | None = None
    git_commit_sha: str | None = None
    ci: BuildkiteMetadata | None = None


@dataclass(frozen=True)
class ExampleResult:
    """Everything produced for one (example, repetition): the task run and all evaluator runs."""

    context: RunContext
    example: ExampleWithId
    example_index: int
    repetition: int
    task_run: RunData
    evaluation_runs: list[EvaluationRun] = field(default_factory=list)


class DatasetStore(Protocol):
    """Turns a user-defined dataset into the examples the task runs on.

    Implementations own example identity: the returned `ExampleWithId` ids are the ones
    recorded against scores. Extra fields on `Example` subclasses are not preserved.
    """

    async def resolve(self, dataset: EvaluationDataset) -> list[ExampleWithId]: ...


class ScoreStore(Protocol):
    """Receives one finished (example, repetition) at a time, as soon as it completes."""

    async def write(self, result: ExampleResult) -> None: ...


__all__ = [
    "DatasetStore",
    "EvaluationDataset",
    "EvaluationDatasetWithId",
    "EvaluationResult",
    "EvaluationRun",
    "Evaluator",
    "EvaluatorParams",
    "Example",
    "ExampleResult",
    "ExampleWithId",
    "ExperimentTaskContext",
    "RanExperiment",
    "RunContext",
    "RunData",
    "ScoreStore",
    "TaskOutput",
    "TranscriptEvaluation",
    "TranscriptEvaluatorParams",
    "TurnEvaluationResult",
]
