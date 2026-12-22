# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Core loop tests. Everything runs in memory: no HTTP, no mocks of transport."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Literal

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

from elastic_evals.api import compute_dataset_id
from elastic_evals.config import ElasticEvalsConfig
from elastic_evals.datasets import InMemoryDatasetStore
from elastic_evals.executor import ElasticEvalsClient
from elastic_evals.export import GitMetadata, InMemoryScoreStore
from elastic_evals.tracing import TracingConfig
from elastic_evals.types import (
    BuildkiteMetadata,
    Direction,
    EvaluationDataset,
    EvaluationResult,
    Evaluator,
    EvaluatorParams,
    Example,
    ExampleResult,
    ExampleWithId,
)


class RecordingEvaluator:
    kind: Literal["llm", "code"] = "code"

    def __init__(self, name: str, score: float) -> None:
        self.name = name
        self.score = score
        self.params: list[EvaluatorParams] = []

    async def evaluate(self, params: EvaluatorParams) -> EvaluationResult:
        self.params.append(params)
        return EvaluationResult(score=self.score, label=self.name)


def _config(**overrides: Any) -> ElasticEvalsConfig:
    fields: dict[str, Any] = {"tracing": TracingConfig(enabled=False), "concurrency": 1}
    fields.update(overrides)
    return ElasticEvalsConfig(**fields)


def _dataset() -> EvaluationDataset:
    return EvaluationDataset(
        name="greetings",
        description="two greetings",
        examples=[
            Example(input={"q": "hi"}, output={"a": "hello"}, metadata={"lang": "en"}),
            Example(input={"q": "hola"}, output={"a": "hello"}, metadata=None),
        ],
    )


async def _echo_task(example: Example) -> dict[str, Any]:
    return {"answer": example.input["q"]}


def _sorted(score_store: InMemoryScoreStore) -> list[ExampleResult]:
    return sorted(score_store.results, key=lambda result: (result.repetition, result.example_index))


@pytest.mark.asyncio
async def test_task_receives_store_examples_and_evaluators_receive_task_output() -> None:
    seen: list[ExampleWithId] = []

    async def task(example: Example) -> str:
        assert isinstance(example, ExampleWithId)
        seen.append(example)
        return f"answer:{example.input['q']}"

    evaluator = RecordingEvaluator("exact", 1.0)
    client = ElasticEvalsClient.local(_config())
    expected_ids = [example.id for example in await InMemoryDatasetStore().resolve(_dataset())]

    await client.run_experiment(dataset=_dataset(), task=task, evaluators=[evaluator])

    assert [example.id for example in seen] == expected_ids
    assert [params.output for params in evaluator.params] == ["answer:hi", "answer:hola"]
    assert evaluator.params[0].expected == {"a": "hello"}
    assert evaluator.params[0].metadata == {"lang": "en"}


@pytest.mark.asyncio
async def test_score_store_receives_one_batch_per_example_with_all_evaluators_in_order() -> None:
    score_store = InMemoryScoreStore()
    evaluators = [RecordingEvaluator("a", 0.1), RecordingEvaluator("b", 0.2), RecordingEvaluator("c", 0.3)]
    client = ElasticEvalsClient(_config(), dataset_store=InMemoryDatasetStore(), score_store=score_store)

    result = await client.run_experiment(dataset=_dataset(), task=_echo_task, evaluators=evaluators)

    batches = _sorted(score_store)
    assert [batch.example_index for batch in batches] == [0, 1]
    assert all([run.name for run in batch.evaluation_runs] == ["a", "b", "c"] for batch in batches)
    assert batches[0].task_run.output == {"answer": "hi"}
    assert batches[0].evaluation_runs[1].result is not None
    assert batches[0].evaluation_runs[1].result.score == 0.2
    assert len(result.evaluation_runs) == 6
    assert len(result.runs) == 2


@pytest.mark.asyncio
async def test_repetitions_produce_a_batch_per_example_per_repetition() -> None:
    client = ElasticEvalsClient.local(_config(repetitions=2))

    await client.run_experiment(dataset=_dataset(), task=_echo_task, evaluators=[RecordingEvaluator("a", 1.0)])

    score_store = client.score_store
    assert isinstance(score_store, InMemoryScoreStore)
    assert {(batch.example_index, batch.repetition) for batch in score_store.results} == {
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
    }


@pytest.mark.asyncio
async def test_run_context_carries_run_level_facts() -> None:
    client = ElasticEvalsClient.local(
        _config(run_id="run-9", suite_id="suite-1", model={"id": "m"}, connector_id="conn", repetitions=1)
    )

    ran = await client.run_experiment(
        dataset=_dataset(), task=_echo_task, evaluators=[RecordingEvaluator("a", 1.0)], experiment_name="named"
    )

    score_store = client.score_store
    assert isinstance(score_store, InMemoryScoreStore)
    context = score_store.results[0].context
    assert context.run_id == "run-9"
    assert context.experiment_id == ran.id
    assert context.experiment_name == "named"
    assert context.suite_id == "suite-1"
    assert context.dataset_id == compute_dataset_id("greetings") == ran.dataset_id
    assert context.model == {"id": "m"}
    assert context.connector_id == "conn"
    assert context.repetitions == 1


@pytest.mark.asyncio
async def test_concurrency_limits_examples_in_flight() -> None:
    in_flight = 0
    max_in_flight = 0

    async def slow_task(example: Example) -> str:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return "x"

    client = ElasticEvalsClient.local(_config(concurrency=2, repetitions=2))

    await client.run_experiment(dataset=_dataset(), task=slow_task, evaluators=[])

    assert max_in_flight == 2


@pytest.mark.asyncio
async def test_zero_evaluators_still_writes_each_example() -> None:
    client = ElasticEvalsClient.local(_config())

    await client.run_experiment(dataset=_dataset(), task=_echo_task, evaluators=[])

    score_store = client.score_store
    assert isinstance(score_store, InMemoryScoreStore)
    assert len(score_store.results) == 2
    assert all(batch.evaluation_runs == [] for batch in score_store.results)


@pytest.mark.asyncio
async def test_failing_score_store_aborts_the_run_and_records_no_experiment() -> None:
    class ExplodingScoreStore:
        async def write(self, result: ExampleResult) -> None:
            raise RuntimeError("store down")

    client = ElasticEvalsClient(_config(), dataset_store=InMemoryDatasetStore(), score_store=ExplodingScoreStore())

    with pytest.raises(RuntimeError, match="store down"):
        await client.run_experiment(dataset=_dataset(), task=_echo_task, evaluators=[])

    assert await client.get_ran_experiments() == []


@pytest.mark.asyncio
async def test_local_run_does_not_log_a_kibana_results_url(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "elastic_evals.executor.client.log_results_url", lambda url, run_id: calls.append((url, run_id))
    )
    client = ElasticEvalsClient.local(_config())

    await client.run_experiment(dataset=_dataset(), task=_echo_task, evaluators=[])

    assert calls == []


@pytest.mark.asyncio
async def test_interaction_trace_id_is_popped_from_dict_output_before_storage() -> None:
    async def task(example: Example) -> dict[str, Any]:
        return {"answer": "x", "_interaction_trace_id": "trace-42"}

    evaluator = RecordingEvaluator("a", 1.0)
    client = ElasticEvalsClient.local(_config())

    await client.run_experiment(dataset=_dataset(), task=task, evaluators=[evaluator])

    score_store = client.score_store
    assert isinstance(score_store, InMemoryScoreStore)
    assert score_store.results[0].task_run.trace_id == "trace-42"
    assert score_store.results[0].task_run.output == {"answer": "x"}
    assert evaluator.params[0].trace_id == "trace-42"


class ExplodingEvaluator:
    kind: Literal["llm", "code"] = "code"
    name = "exploding"

    def __init__(self, error: BaseException) -> None:
        self.error = error

    async def evaluate(self, params: EvaluatorParams) -> EvaluationResult:
        raise self.error


@pytest.mark.asyncio
async def test_raising_evaluator_is_recorded_as_error_and_run_continues() -> None:
    evaluators: list[Evaluator] = [
        RecordingEvaluator("a", 0.1),
        ExplodingEvaluator(RuntimeError("Kibana unavailable")),
        RecordingEvaluator("c", 0.3),
    ]
    client = ElasticEvalsClient.local(_config())

    ran = await client.run_experiment(dataset=_dataset(), task=_echo_task, evaluators=evaluators)

    store = client.score_store
    assert isinstance(store, InMemoryScoreStore)
    for batch in _sorted(store):
        assert [run.name for run in batch.evaluation_runs] == ["a", "exploding", "c"]
        error_run = batch.evaluation_runs[1]
        assert error_run.result is not None
        assert error_run.result.score is None
        assert error_run.result.label == "error"
        assert error_run.result.explanation == "RuntimeError: Kibana unavailable"
    assert len(ran.evaluation_runs) == 6
    assert await client.get_ran_experiments() == [ran]


@pytest.mark.asyncio
async def test_raising_evaluator_is_logged_at_error_level(caplog: pytest.LogCaptureFixture) -> None:
    client = ElasticEvalsClient.local(_config())

    with caplog.at_level("ERROR"):
        await client.run_experiment(
            dataset=_dataset(), task=_echo_task, evaluators=[ExplodingEvaluator(ValueError("bad params"))]
        )

    messages = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert any("exploding" in message and "bad params" in message for message in messages)


@pytest.mark.asyncio
async def test_non_exception_base_exceptions_still_abort_the_run() -> None:
    class Abort(BaseException):
        pass

    client = ElasticEvalsClient.local(_config())

    with pytest.raises(Abort):
        await client.run_experiment(dataset=_dataset(), task=_echo_task, evaluators=[ExplodingEvaluator(Abort())])


@pytest.mark.asyncio
@pytest.mark.usefixtures("reset_tracer_provider")
async def test_run_starts_tracing_when_enabled_and_produces_trace_ids() -> None:
    evaluator = RecordingEvaluator("a", 1.0)
    client = ElasticEvalsClient.local(_config(tracing=TracingConfig(enabled=True, endpoint="http://localhost:9")))

    await client.run_experiment(dataset=_dataset(), task=_echo_task, evaluators=[evaluator])
    provider = trace.get_tracer_provider()
    await client.run_experiment(dataset=_dataset(), task=_echo_task, evaluators=[evaluator])

    assert isinstance(provider, TracerProvider)
    assert trace.get_tracer_provider() is provider
    assert all(params.trace_id for params in evaluator.params)


@pytest.mark.asyncio
async def test_progress_is_logged_through_the_given_logger(caplog: pytest.LogCaptureFixture) -> None:
    client = ElasticEvalsClient.local(_config(), logger=logging.getLogger("myapp.evals"))

    with caplog.at_level(logging.INFO):
        await client.run_experiment(dataset=_dataset(), task=_echo_task, evaluators=[RecordingEvaluator("a", 1.0)])

    progress = [record for record in caplog.records if "Starting experiment" in record.getMessage()]
    assert [record.name for record in progress] == ["myapp.evals"]


@pytest.mark.asyncio
async def test_configured_git_revision_is_recorded_instead_of_the_working_directory() -> None:
    client = ElasticEvalsClient.local(_config(git=GitMetadata(branch="main", commit_sha="a171e05")))

    await client.run_experiment(dataset=_dataset(), task=_echo_task, evaluators=[RecordingEvaluator("a", 1.0)])

    score_store = client.score_store
    assert isinstance(score_store, InMemoryScoreStore)
    context = score_store.results[0].context
    assert (context.git_branch, context.git_commit_sha) == ("main", "a171e05")


@pytest.mark.asyncio
async def test_buildkite_build_is_recorded_only_inside_buildkite(monkeypatch: pytest.MonkeyPatch) -> None:
    async def recorded_build() -> BuildkiteMetadata | None:
        client = ElasticEvalsClient.local(_config())
        await client.run_experiment(dataset=_dataset(), task=_echo_task, evaluators=[RecordingEvaluator("a", 1.0)])
        assert isinstance(client.score_store, InMemoryScoreStore)
        return client.score_store.results[0].context.ci

    for name in [name for name in os.environ if name.startswith("BUILDKITE_")]:
        monkeypatch.delenv(name)
    assert await recorded_build() is None

    monkeypatch.setenv("BUILDKITE_BUILD_ID", "build-1")
    monkeypatch.setenv("BUILDKITE_PIPELINE_SLUG", "evals-daily")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "false")
    assert await recorded_build() == BuildkiteMetadata(build_id="build-1", pipeline_slug="evals-daily")


class DirectedEvaluator:
    kind: Literal["llm", "code"] = "code"

    def __init__(self, name: str, direction: Direction | None, result_direction: Direction | None = None) -> None:
        self.name = name
        self.direction = direction
        self.result_direction = result_direction

    async def evaluate(self, params: EvaluatorParams) -> EvaluationResult:
        return EvaluationResult(score=0.0, direction=self.result_direction)


@pytest.mark.asyncio
async def test_evaluation_runs_carry_kind_and_direction_with_the_result_overriding_the_evaluator() -> None:
    score_store = InMemoryScoreStore()
    evaluators: list[Evaluator] = [
        DirectedEvaluator("declared", "minimize"),
        DirectedEvaluator("overridden", "maximize", result_direction="neutral"),
        DirectedEvaluator("undeclared", None),
        RecordingEvaluator("plain", 1.0),
    ]
    client = ElasticEvalsClient(_config(), dataset_store=InMemoryDatasetStore(), score_store=score_store)

    await client.run_experiment(dataset=_dataset(), task=_echo_task, evaluators=evaluators)

    runs = _sorted(score_store)[0].evaluation_runs
    assert [run.direction for run in runs] == ["minimize", "neutral", None, None]
    assert {run.kind for run in runs} == {"code"}


class UppercaseKindEvaluator:
    name = "legacy"
    kind: Literal["LLM", "CODE"] = "CODE"

    async def evaluate(self, params: EvaluatorParams) -> EvaluationResult:
        return EvaluationResult(score=1.0)


@pytest.mark.asyncio
async def test_an_evaluator_class_with_an_unknown_kind_fails_the_run_before_any_task() -> None:
    task_calls: list[Example] = []

    async def task(example: Example) -> str:
        task_calls.append(example)
        return "answer"

    client = ElasticEvalsClient.local(_config())

    with pytest.raises(ValueError, match='kind must be "llm" or "code", got "CODE"'):
        await client.run_experiment(dataset=_dataset(), task=task, evaluators=[UppercaseKindEvaluator()])  # type: ignore[list-item]

    assert task_calls == []
