# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Score documents of transcript runs: one transcript per (example, repetition), turn scores, no `task.output`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from elastic_evals.api import MAX_TURN_SCORES_PER_REQUEST, IngestScoresRequest, IngestScoresResponse
from elastic_evals.api.scores_client import KibanaScoresClient
from elastic_evals.export import KibanaScoreStore
from elastic_evals.multi_turn import Transcript
from elastic_evals.types import (
    EvaluationResult,
    EvaluationRun,
    ExampleResult,
    ExampleWithId,
    RunContext,
    RunData,
    TurnEvaluationResult,
)

FIXTURES = Path(__file__).parent.parent / "fixtures" / "multi_turn"
TRANSCRIPT = Transcript.model_validate(
    json.loads((FIXTURES / "examples.json").read_text())["transcripts"]["single_conversation"]
)
CONTEXT = RunContext(
    run_id="run-1",
    experiment_id="exp-1",
    experiment_name="multi-turn",
    suite_id=None,
    dataset_id="dataset-1",
    dataset_name="dataset",
    repetitions=1,
    hostname="worker",
)


def _turn_result(turn_id: str, index: int, score: float | None, explanation: str | None = None) -> TurnEvaluationResult:
    return TurnEvaluationResult(
        conversation_id="default",
        turn_id=turn_id,
        turn_index=index,
        trace_ids=[f"trace-{turn_id}"],
        result=EvaluationResult(score=score, explanation=explanation),
    )


def _result(runs: list[EvaluationRun], output: Any = TRANSCRIPT) -> ExampleResult:
    return ExampleResult(
        context=CONTEXT,
        example=ExampleWithId(id="ex-1", input={"turns": [{"id": "t1", "message": "hi"}]}),
        example_index=2,
        repetition=1,
        task_run=RunData(
            example_index=2,
            repetition=1,
            input={},
            expected=None,
            metadata=None,
            output=output,
            trace_id="task-trace",
        ),
        evaluation_runs=runs,
    )


def _client() -> AsyncMock:
    client = AsyncMock(spec=KibanaScoresClient)
    client.ingest_scores.return_value = IngestScoresResponse(ingested=1, conflicted=0, failed=[])
    return client


def _requests(client: AsyncMock) -> list[IngestScoresRequest]:
    return [call.args[0] for call in client.ingest_scores.await_args_list]


@pytest.mark.asyncio
async def test_a_transcript_run_sends_its_transcript_once_with_turn_scores() -> None:
    client = _client()
    runs = [
        EvaluationRun(name="correctness", result=EvaluationResult(score=1.0), kind="llm", direction="maximize"),
        EvaluationRun(
            name="correctness (per turn)",
            result=EvaluationResult(score=0.5),
            kind="llm",
            direction="maximize",
            turn_results=[_turn_result("t1", 0, 1.0, "x" * 5000), _turn_result("t2", 1, 0.0)],
        ),
    ]

    await KibanaScoreStore(client).write(_result(runs))

    [request] = _requests(client)
    assert [item.evaluator.name for item in request.scores] == ["correctness", "correctness (per turn)"]
    assert all(item.task.output is None for item in request.scores)
    body = request.model_dump(exclude_none=True)
    assert all("output" not in item["task"] for item in body["scores"])

    assert request.transcripts is not None
    [transcript] = request.transcripts
    assert transcript.example.model_dump() == {
        "id": "ex-1",
        "index": 2,
        "dataset": {"id": "dataset-1", "name": "dataset"},
    }
    assert transcript.task.model_dump() == {"repetition_index": 1, "trace_id": "task-trace"}
    assert transcript.transcript == TRANSCRIPT

    assert request.turn_scores is not None
    assert [
        (score.conversation.key, score.turn.id, score.turn.index, score.turn.trace_ids, score.evaluator.score)
        for score in request.turn_scores
    ] == [("default", "t1", 0, ["trace-t1"], 1.0), ("default", "t2", 1, ["trace-t2"], 0.0)]
    first = request.turn_scores[0]
    assert first.task.repetition_index == 1
    assert first.evaluator.name == "correctness (per turn)"
    assert (first.evaluator.kind, first.evaluator.direction) == ("llm", "maximize")
    assert first.evaluator.explanation is not None and len(first.evaluator.explanation) == 4096


@pytest.mark.asyncio
async def test_single_turn_runs_keep_task_output_and_send_no_transcript() -> None:
    client = _client()
    await KibanaScoreStore(client).write(
        _result([EvaluationRun(name="latency", result=EvaluationResult(score=1.0))], output={"answer": "hi"})
    )
    [request] = _requests(client)
    assert request.scores[0].task.output == {"answer": "hi"}
    assert request.transcripts is None and request.turn_scores is None


@pytest.mark.asyncio
async def test_a_transcript_is_sent_even_without_evaluator_results() -> None:
    client = _client()
    await KibanaScoreStore(client).write(_result([]))
    [request] = _requests(client)
    assert request.scores == []
    assert request.transcripts is not None and len(request.transcripts) == 1


@pytest.mark.asyncio
async def test_turn_scores_over_the_request_limit_are_split() -> None:
    client = _client()
    turn_results = [_turn_result(f"t{index}", index, 1.0) for index in range(MAX_TURN_SCORES_PER_REQUEST + 3)]
    runs = [EvaluationRun(name="judge (per turn)", result=EvaluationResult(score=1.0), turn_results=turn_results)]

    await KibanaScoreStore(client).write(_result(runs))

    first, second = _requests(client)
    assert len(first.scores) == 1 and first.transcripts is not None
    assert first.turn_scores is not None and len(first.turn_scores) == MAX_TURN_SCORES_PER_REQUEST
    assert second.scores == [] and second.transcripts is None
    assert second.turn_scores is not None and [score.turn.id for score in second.turn_scores] == [
        f"t{index}" for index in range(MAX_TURN_SCORES_PER_REQUEST, MAX_TURN_SCORES_PER_REQUEST + 3)
    ]
