# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Score ingest request builder helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from elastic_evals.api import (
    MAX_TURN_SCORES_PER_REQUEST,
    Ci,
    Dataset,
    Environment,
    IngestConversationRef,
    IngestEvaluator,
    IngestExample,
    IngestExampleRef,
    IngestGit,
    IngestMetadata,
    IngestScoreItem,
    IngestScoresRequest,
    IngestTask,
    IngestTranscript,
    IngestTranscriptTask,
    IngestTurnRef,
    IngestTurnScore,
    IngestTurnTask,
    Model,
    RunMetadata,
)
from elastic_evals.multi_turn.rules import to_transcript
from elastic_evals.types import EvaluationRun, RunData

MAX_EXPLANATION_LENGTH = 4096


def build_ingest_scores_request(
    *,
    run_id: str,
    experiment_id: str,
    suite_id: str | None,
    task_model: Model,
    evaluator_model: Model,
    run_metadata: RunMetadata,
    environment: Environment,
    ci: Ci | None,
    dataset_id: str,
    dataset_name: str,
    example_id: str,
    example_index: int,
    example_input: dict[str, Any] | None,
    task_run: RunData,
    evaluation_runs: Sequence[EvaluationRun],
    experiment_name: str | None = None,
) -> IngestScoresRequest:
    """Build one ingest request carrying every evaluator result for a single (example, repetition)."""
    git: IngestGit | None = None
    if run_metadata.git_branch or run_metadata.git_commit_sha:
        git = IngestGit(
            branch=run_metadata.git_branch,
            commit_sha=run_metadata.git_commit_sha,
        )

    metadata = IngestMetadata(
        execution_id=run_id,
        suite_id=suite_id,
        total_repetitions=run_metadata.total_repetitions,
        hostname=environment.hostname,
        git=git,
        ci=ci.buildkite if ci else None,
    )

    dataset = Dataset(id=dataset_id, name=dataset_name)
    example = IngestExample(
        id=example_id,
        index=example_index,
        dataset=dataset,
        input=example_input,
    )
    transcript = to_transcript(task_run.output)
    # A transcript is stored once on its own, and the scores point to it.
    task = IngestTask(
        repetition_index=task_run.repetition,
        trace_id=task_run.trace_id,
        output=task_run.output if isinstance(task_run.output, dict) and transcript is None else None,
    )
    example_ref = IngestExampleRef(id=example_id, index=example_index, dataset=dataset)
    turn_scores = [
        turn_score
        for evaluation_run in evaluation_runs
        for turn_score in _build_turn_scores(evaluation_run, example_ref, task_run)
    ]

    return IngestScoresRequest(
        experiment_id=experiment_id,
        experiment_name=experiment_name,
        task_model=task_model,
        evaluator_model=evaluator_model,
        metadata=metadata,
        scores=[
            IngestScoreItem(example=example, task=task, evaluator=_build_ingest_evaluator(evaluation_run))
            for evaluation_run in evaluation_runs
        ],
        turn_scores=turn_scores or None,
        transcripts=(
            [
                IngestTranscript(
                    example=example_ref,
                    task=IngestTranscriptTask(repetition_index=task_run.repetition, trace_id=task_run.trace_id),
                    transcript=transcript,
                )
            ]
            if transcript is not None
            else None
        ),
    )


def split_ingest_request(request: IngestScoresRequest) -> list[IngestScoresRequest]:
    """Split a request whose turn scores exceed the per-request limit; the first part carries the scores."""
    turn_scores = request.turn_scores or []
    if len(turn_scores) <= MAX_TURN_SCORES_PER_REQUEST:
        return [request]
    chunks = [
        turn_scores[start : start + MAX_TURN_SCORES_PER_REQUEST]
        for start in range(0, len(turn_scores), MAX_TURN_SCORES_PER_REQUEST)
    ]
    first = request.model_copy(update={"turn_scores": chunks[0]})
    rest = [
        request.model_copy(update={"scores": [], "transcripts": None, "turn_scores": chunk}) for chunk in chunks[1:]
    ]
    return [first, *rest]


def _build_turn_scores(
    evaluation_run: EvaluationRun, example_ref: IngestExampleRef, task_run: RunData
) -> list[IngestTurnScore]:
    return [
        IngestTurnScore(
            example=example_ref,
            task=IngestTurnTask(repetition_index=task_run.repetition),
            conversation=IngestConversationRef(key=turn.conversation_id),
            turn=IngestTurnRef(id=turn.turn_id, index=turn.turn_index, trace_ids=turn.trace_ids),
            evaluator=IngestEvaluator(
                name=evaluation_run.name,
                score=turn.result.score,
                label=turn.result.label,
                explanation=turn.result.explanation[:MAX_EXPLANATION_LENGTH] if turn.result.explanation else None,
                metadata=turn.result.metadata,
                kind=evaluation_run.kind,
                direction=evaluation_run.direction,
            ),
        )
        for turn in evaluation_run.turn_results or []
    ]


def _build_ingest_evaluator(evaluation_run: EvaluationRun) -> IngestEvaluator:
    evaluator_result = evaluation_run.result
    return IngestEvaluator(
        name=evaluation_run.name,
        score=evaluator_result.score if evaluator_result else None,
        label=evaluator_result.label if evaluator_result else None,
        explanation=evaluator_result.explanation if evaluator_result else None,
        metadata=evaluator_result.metadata if evaluator_result else None,
        trace_id=evaluation_run.trace_id,
        kind=evaluation_run.kind,
        direction=evaluation_run.direction,
    )
