# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Grading transcripts at each evaluator's scope in `run_experiment`, the coverage check, and Kibana-run evaluators."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any, Literal
from unittest.mock import AsyncMock

import pytest

from elastic_evals.api import (
    EvaluateRequest,
    EvaluateResponse,
    EvaluateResult,
    EvaluateResultTurn,
    EvaluatorError,
    EvaluatorIdentity,
    EvaluatorScore,
    KibanaEvaluatorsClient,
    MultiTurnEvaluationSubject,
)
from elastic_evals.config import ElasticEvalsConfig
from elastic_evals.evaluators import KibanaEvaluatorConfig, create_latency_evaluator, kibana_evaluators, with_scope
from elastic_evals.executor import CoverageError, ElasticEvalsClient
from elastic_evals.multi_turn import EvaluatorScope, Transcript
from elastic_evals.tracing import TracingConfig
from elastic_evals.types import (
    EvaluationDataset,
    EvaluationResult,
    EvaluationRun,
    EvaluatorParams,
    Example,
    ExampleWithId,
    ExperimentTaskContext,
)

FIXTURES = Path(__file__).parent.parent / "fixtures" / "multi_turn"
SHARED = json.loads((FIXTURES / "examples.json").read_text())


class ScoringEvaluator:
    """Scores 1.0 for turn t1, 0.5 for t2, 0.0 for t3 and 0.75 for anything else; records what it saw.

    With `unscored`, it returns no score at all.
    """

    kind: Literal["llm", "code"] = "code"

    def __init__(self, name: str, default_scope: EvaluatorScope | None = None, *, unscored: bool = False) -> None:
        self.name = name
        self.default_scope = default_scope
        self.unscored = unscored
        self.params: list[EvaluatorParams] = []

    async def evaluate(self, params: EvaluatorParams) -> EvaluationResult:
        self.params.append(params)
        if self.unscored:
            return EvaluationResult(score=None, label="unavailable")
        turn_id = params.output.get("id") if isinstance(params.output, dict) else None
        return EvaluationResult(score={"t1": 1.0, "t2": 0.5, "t3": 0.0}.get(str(turn_id), 0.75), label=turn_id)


def _config(**overrides: Any) -> ElasticEvalsConfig:
    fields: dict[str, Any] = {"tracing": TracingConfig(enabled=False), "concurrency": 1, "model": {"id": "model-a"}}
    fields.update(overrides)
    return ElasticEvalsConfig(**fields)


def _dataset(name: str = "single_conversation") -> EvaluationDataset:
    example = SHARED["examples"][name]
    return EvaluationDataset(
        name="multi-turn",
        description="shared fixture",
        examples=[Example(input=example["input"], output=example["output"])],
    )


def _transcript(name: str = "single_conversation") -> Transcript:
    return Transcript.model_validate(SHARED["transcripts"][name])


def _by_name(runs: list[EvaluationRun]) -> dict[str, EvaluationRun]:
    return {run.name: run for run in runs}


@pytest.mark.asyncio
async def test_each_evaluator_is_graded_at_its_scope_with_derived_names() -> None:
    contexts: list[ExperimentTaskContext] = []

    async def task(example: ExampleWithId, context: ExperimentTaskContext) -> Transcript:
        contexts.append(context)
        return _transcript()

    judge = ScoringEvaluator("judge")
    tokens = ScoringEvaluator("input_tokens", default_scope="summed")
    coherence = ScoringEvaluator("coherence", default_scope="conversation")
    config = _config(run_id="run-42")
    client = ElasticEvalsClient.local(config)

    experiment = await client.run_experiment(
        dataset=_dataset(),
        task=task,
        evaluators=[
            judge,
            with_scope(judge, "turn"),
            with_scope(judge, "turn", combine="min", turns=["t1", "t3"]),
            with_scope(judge, "conversation"),
            tokens,
            coherence,
        ],
    )

    [context] = contexts
    assert (context.example_index, context.repetition) == (0, 0)
    assert context.run_key.execution_id == "run-42"
    assert context.run_key.model == "model-a"
    assert context.run_key.repetition == 0
    assert context.run_key.example_id

    runs = _by_name(experiment.evaluation_runs)
    assert list(runs) == [
        "judge",
        "judge (per turn)",
        "judge (turns t1 t3, lowest)",
        "judge (conversation)",
        "input_tokens",
        "coherence",
    ]

    final = runs["judge"]
    assert final.result is not None and final.result.score == 0.0 and final.turn_results is None

    per_turn = runs["judge (per turn)"]
    assert per_turn.result is not None and per_turn.result.score == 0.5
    assert per_turn.result.explanation == "Average of 3 of 3 turn scores"
    assert per_turn.turn_results is not None
    assert [(turn.turn_id, turn.turn_index, turn.result.score) for turn in per_turn.turn_results] == [
        ("t1", 0, 1.0),
        ("t2", 1, 0.5),
        ("t3", 2, 0.0),
    ]
    assert per_turn.turn_results[1].trace_ids == [
        "3df7651916cd43dd8448eb211c80319f",
        "4ef7651916cd43dd8448eb211c8031a0",
    ]

    lowest = runs["judge (turns t1 t3, lowest)"]
    assert lowest.result is not None and lowest.result.score == 0.0
    assert lowest.result.metadata is not None
    assert lowest.result.metadata["scope"] == {"scope": "turn", "combine": "min", "turn_ids": ["t1", "t3"]}

    summed = runs["input_tokens"]
    assert summed.result is not None and summed.result.score == 1.5
    assert summed.result.explanation == "Sum of 3 of 3 turn scores"
    assert summed.turn_results is not None and len(summed.turn_results) == 3

    assert runs["coherence"].result is not None and runs["coherence"].result.score == 0.75
    assert runs["judge (conversation)"].result is not None

    # What the evaluators saw: the final turn with its expected answer, then the whole conversation.
    final_params = judge.params[0]
    assert final_params.output["id"] == "t3"
    assert final_params.input["question"] == "Is it open source?"
    assert final_params.trace_id == "5ff7651916cd43dd8448eb211c8031a1"
    final_expected = final_params.expected
    assert isinstance(final_expected, dict)
    assert final_expected["expected"].startswith("Elasticsearch is a search engine")
    assert "turns" not in final_expected
    t1_params = next(params for params in judge.params if params.output.get("id") == "t1")
    assert isinstance(t1_params.expected, dict)
    assert t1_params.expected["expected"] == "A distributed search and analytics engine."
    conversation_params = coherence.params[0]
    assert len(conversation_params.output["conversations"]) == 1
    assert len(conversation_params.output["messages"]) == 6
    assert conversation_params.trace_id == "5ff7651916cd43dd8448eb211c8031a1"


@pytest.mark.asyncio
async def test_tasks_returning_transcript_dicts_are_graded_too() -> None:
    async def task(example: ExampleWithId) -> dict[str, Any]:
        return copy.deepcopy(SHARED["transcripts"]["single_conversation"])

    client = ElasticEvalsClient.local(_config())
    experiment = await client.run_experiment(dataset=_dataset(), task=task, evaluators=[ScoringEvaluator("judge")])
    [run] = experiment.runs.values()
    assert isinstance(run.output, Transcript)
    assert experiment.evaluation_runs[0].result is not None and experiment.evaluation_runs[0].result.score == 0.0


@pytest.mark.asyncio
async def test_a_turn_list_missing_from_the_transcript_is_an_error_result() -> None:
    async def task(example: ExampleWithId) -> Transcript:
        return _transcript()

    client = ElasticEvalsClient.local(_config())
    experiment = await client.run_experiment(
        dataset=_dataset(),
        task=task,
        evaluators=[ScoringEvaluator("judge"), with_scope(ScoringEvaluator("other"), "turn", turns=["t9"])],
    )
    runs = _by_name(experiment.evaluation_runs)
    errored = runs["other (turns t9)"]
    assert errored.result is not None and errored.result.label == "error"
    assert "Turns not found in the transcript: t9" in (errored.result.explanation or "")


@pytest.mark.asyncio
async def test_a_failed_run_has_no_final_turn_or_conversation_score() -> None:
    async def task(example: ExampleWithId) -> Transcript:
        return _transcript("failed_choosing_next_message")

    judge = ScoringEvaluator("judge")
    client = ElasticEvalsClient.local(_config())
    experiment = await client.run_experiment(
        dataset=_dataset(),
        task=task,
        evaluators=[judge, with_scope(judge, "conversation"), with_scope(judge, "turn")],
    )

    runs = _by_name(experiment.evaluation_runs)
    for name in ("judge", "judge (conversation)"):
        result = runs[name].result
        assert result is not None and result.score is None and result.label == "unavailable"
        assert result.explanation == "The run failed during next_message before its final turn completed"
    per_turn = runs["judge (per turn)"]
    assert per_turn.result is not None and per_turn.result.score == 0.75
    assert [params.output["id"] for params in judge.params] == ["t1", "t2"]


@pytest.mark.asyncio
async def test_coverage_fails_a_multi_turn_run_without_any_score() -> None:
    async def task(example: ExampleWithId) -> Transcript:
        return _transcript()

    client = ElasticEvalsClient.local(_config())
    with pytest.raises(CoverageError, match="1 run\\(s\\) produced no result or no score: example 0 repetition 0"):
        await client.run_experiment(
            dataset=_dataset(), task=task, evaluators=[ScoringEvaluator("judge", unscored=True)]
        )


@pytest.mark.asyncio
async def test_coverage_reports_recorded_failures_instead_of_failing(caplog: pytest.LogCaptureFixture) -> None:
    async def task(example: ExampleWithId) -> Transcript:
        return _transcript("failed_midway")

    logger = logging.getLogger("test-coverage")
    client = ElasticEvalsClient.local(_config(), logger)
    with caplog.at_level(logging.WARNING, logger="test-coverage"):
        await client.run_experiment(
            dataset=_dataset(), task=task, evaluators=[ScoringEvaluator("judge", unscored=True)]
        )
    assert "1 multi-turn run(s) recorded a failure: example 0 repetition 0 (agent_call)" in caplog.text


@pytest.mark.asyncio
async def test_coverage_only_warns_for_single_turn_runs(caplog: pytest.LogCaptureFixture) -> None:
    async def task(example: ExampleWithId) -> dict[str, Any]:
        return {"answer": "hi"}

    logger = logging.getLogger("test-coverage-single")
    client = ElasticEvalsClient.local(_config(), logger)
    with caplog.at_level(logging.WARNING, logger="test-coverage-single"):
        await client.run_experiment(
            dataset=EvaluationDataset(name="single", description="", examples=[Example(input={"q": "hi"})]),
            task=task,
            evaluators=[ScoringEvaluator("judge", unscored=True)],
        )
    assert "1 run(s) got no score from any evaluator: example 0 repetition 0" in caplog.text


def _identity(name: str) -> EvaluatorIdentity:
    return EvaluatorIdentity(name=name, version="1", kind="llm")


def _kibana_client(responses: dict[str, EvaluateResponse]) -> AsyncMock:
    """Answers each `_evaluate` call by the scope it asks for."""
    client = AsyncMock(spec=KibanaEvaluatorsClient)

    async def evaluate(request: EvaluateRequest) -> EvaluateResponse:
        assert isinstance(request.subject, MultiTurnEvaluationSubject)
        assert request.subject.scope is not None
        return responses[request.subject.scope.scope]

    client.evaluate.side_effect = evaluate
    return client


@pytest.mark.asyncio
async def test_kibana_evaluators_send_one_multi_turn_subject_per_transcript_and_scope() -> None:
    final = EvaluateResponse(
        results=[
            EvaluateResult(
                status="ok", evaluator=_identity("correctness"), scores=[EvaluatorScore(name="correctness", score=1.0)]
            ),
            EvaluateResult(
                status="ok",
                evaluator=_identity("groundedness"),
                scores=[EvaluatorScore(name="groundedness", score=0.5)],
            ),
        ]
    )
    per_turn = EvaluateResponse(
        results=[
            EvaluateResult(
                status="ok",
                evaluator=_identity("correctness"),
                scores=[EvaluatorScore(name="correctness", score=0.5)],
                turns=[
                    EvaluateResultTurn(
                        turn_id="t1",
                        conversation_id="default",
                        turn_index=0,
                        status="ok",
                        scores=[EvaluatorScore(name="correctness", score=1.0)],
                    ),
                    EvaluateResultTurn(
                        turn_id="t2",
                        conversation_id="default",
                        turn_index=1,
                        status="error",
                        error=EvaluatorError(message="judge failed"),
                    ),
                ],
            ),
            EvaluateResult(
                status="ok",
                evaluator=_identity("groundedness"),
                scores=[EvaluatorScore(name="groundedness", score=0.0)],
            ),
        ]
    )
    client = _kibana_client({"final_turn": final, "turn": per_turn})
    correctness, groundedness = kibana_evaluators(
        [
            KibanaEvaluatorConfig(name="correctness", kind="llm", connector_id="judge"),
            KibanaEvaluatorConfig(name="groundedness", kind="llm", connector_id="judge"),
        ],
        client=client,
    )
    transcript = _transcript()
    transcript.conversations[0].turns[0].trace_ids.append("not-a-trace-id")
    transcript.conversations[0].turns[0].steps = [{"type": "tool_call"}]

    async def task(example: ExampleWithId) -> Transcript:
        return transcript

    experiment = await ElasticEvalsClient.local(_config()).run_experiment(
        dataset=_dataset(),
        task=task,
        evaluators=[correctness, groundedness, with_scope(correctness, "turn")],
    )

    assert client.evaluate.await_count == 2
    subjects = [call.args[0].subject for call in client.evaluate.await_args_list]
    first = subjects[0]
    assert isinstance(first, MultiTurnEvaluationSubject)
    assert first.mode == "multi-turn"
    assert [turn.turn_id for turn in first.turns] == ["t1", "t2", "t3"]
    assert first.turns[0].trace_ids == ["2cf7651916cd43dd8448eb211c80319e"]
    assert first.turns[0].reference_data == {"expected": "A distributed search and analytics engine."}
    assert first.turns[2].reference_data is None
    assert first.reference_data == {"expected": SHARED["examples"]["single_conversation"]["output"]["expected"]}
    assert first.transcript is not None and first.transcript.conversations[0].turns[0].steps is None
    assert first.scope is not None and first.scope.scope == "final_turn"
    body = client.evaluate.await_args_list[1].args[0].model_dump(exclude_none=True)
    assert body["subject"]["scope"] == {"scope": "turn", "combine": "mean"}
    assert [evaluator["name"] for evaluator in body["evaluators"]] == ["correctness", "groundedness"]

    runs = _by_name(experiment.evaluation_runs)
    assert runs["correctness"].result is not None and runs["correctness"].result.score == 1.0
    assert runs["groundedness"].result is not None and runs["groundedness"].result.score == 0.5
    scoped = runs["correctness (per turn)"]
    assert scoped.result is not None and scoped.result.score == 0.5
    assert scoped.turn_results is not None
    assert [(turn.turn_id, turn.result.score, turn.result.label) for turn in scoped.turn_results] == [
        ("t1", 1.0, None),
        ("t2", None, "error"),
    ]
    assert scoped.turn_results[0].trace_ids[0] == "2cf7651916cd43dd8448eb211c80319e"
    assert scoped.turn_results[1].result.explanation == "judge failed"


@pytest.mark.asyncio
async def test_kibana_trace_evaluators_default_to_summed_and_need_a_traced_turn() -> None:
    client = AsyncMock(spec=KibanaEvaluatorsClient)
    latency = create_latency_evaluator(client=client)
    assert getattr(latency, "default_scope") == "summed"

    untraced = Transcript.model_validate(
        {
            "conversations": [
                {
                    "id": "default",
                    "turns": [
                        {
                            "id": "t1",
                            "index": 0,
                            "conversation_id": "default",
                            "message": "hi",
                            "trace_ids": [],
                            "status": "completed",
                        }
                    ],
                }
            ]
        }
    )

    async def task(example: ExampleWithId) -> Transcript:
        return untraced

    with pytest.raises(CoverageError):
        await ElasticEvalsClient.local(_config()).run_experiment(dataset=_dataset(), task=task, evaluators=[latency])
    client.evaluate.assert_not_awaited()
