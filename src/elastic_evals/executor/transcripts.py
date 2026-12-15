# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Grading multi-turn transcripts at each evaluator's scope, and the run coverage check."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from elastic_evals.multi_turn.models import EvaluatorScope, EvaluatorScopeConfig, Transcript, TranscriptTurn
from elastic_evals.multi_turn.rules import (
    ResolvedScopeConfig,
    combine_turn_values,
    derive_score_name,
    get_transcript_turns,
    resolve_expected,
    resolve_scope_config,
    select_turns,
    to_transcript,
)
from elastic_evals.types import (
    EvaluationResult,
    EvaluationRun,
    EvaluatorParams,
    ExampleWithId,
    RunData,
    TranscriptEvaluation,
    TranscriptEvaluatorParams,
    TurnEvaluationResult,
)

# Turns of one example graded in parallel by one evaluator.
TURN_CONCURRENCY = 4

_COMBINE_LABELS = {"sum": "Sum", "mean": "Average", "min": "Lowest"}


def _to_messages(turns: list[TranscriptTurn]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for turn in turns:
        messages.append({"role": "user", "message": turn.message})
        if turn.reply is not None:
            messages.append({"role": "assistant", "message": turn.reply})
    return messages


def to_turn_output(turn: TranscriptTurn) -> dict[str, Any]:
    """What an evaluator sees as the task output for one turn."""
    return {
        **turn.model_dump(exclude_none=True),
        "messages": _to_messages([turn]),
        "traceId": turn.trace_ids[-1] if turn.trace_ids else None,
        "traceIds": list(turn.trace_ids),
    }


def to_conversation_output(transcript: Transcript) -> dict[str, Any]:
    """What an evaluator sees as the task output for the whole conversation."""
    turns = get_transcript_turns(transcript)
    trace_ids = [trace_id for turn in turns for trace_id in turn.trace_ids]
    return {
        **transcript.model_dump(exclude_none=True),
        "messages": _to_messages(turns),
        "traceId": trace_ids[-1] if trace_ids else None,
        "traceIds": trace_ids,
    }


def to_evaluator_expected(output: Any, scope: EvaluatorScope, turn_id: str | None = None) -> Any:
    """The expected value an evaluator sees for a scope.

    Multi-turn outputs keep their shape, with `expected` set to the answer for the scope and
    `turns` removed, so evaluators that read `expected["expected"]` work unchanged. Other
    outputs follow `resolve_expected`.
    """
    expected = resolve_expected(output=output, scope=scope, turn_id=turn_id)
    if not isinstance(output, Mapping) or ("expected" not in output and "turns" not in output):
        return expected
    rest = {key: value for key, value in output.items() if key != "turns"}
    return {**rest, "expected": expected}


def _to_turn_input(example_input: Any, turn: TranscriptTurn) -> dict[str, Any]:
    base = dict(example_input) if isinstance(example_input, Mapping) else {}
    return {
        **base,
        "question": turn.message,
        "turn": {"id": turn.id, "conversation_id": turn.conversation_id, "message": turn.message},
    }


def resolve_evaluator_scope(evaluator: object) -> tuple[ResolvedScopeConfig, str]:
    """Return what an evaluator grades in multi-turn runs and the name its score is stored under."""
    default_scope: EvaluatorScope | None = getattr(evaluator, "default_scope", None)
    override: EvaluatorScopeConfig | None = getattr(evaluator, "scope", None)
    config = resolve_scope_config(default_scope=default_scope, override=override)
    name = derive_score_name(evaluator_name=getattr(evaluator, "name"), config=config, default_scope=default_scope)
    return config, name


@dataclass(frozen=True)
class ScopedEvaluation:
    # The score name: the evaluator name, or a derived one when the scope changed.
    name: str
    config: ResolvedScopeConfig
    result: EvaluationResult
    turn_results: list[TurnEvaluationResult] | None = None


def _combine_results(turn_results: list[TurnEvaluationResult], config: ResolvedScopeConfig) -> EvaluationResult:
    method = "sum" if config.scope == "summed" else config.combine
    scores = [turn.result.score for turn in turn_results]
    score = combine_turn_values(scores, method)
    scored = sum(1 for value in scores if isinstance(value, (int, float)))
    scope_metadata: dict[str, Any] = {"scope": config.scope, "combine": method}
    if config.turn_ids:
        scope_metadata["turn_ids"] = list(config.turn_ids)
    return EvaluationResult(
        score=score,
        label=("incomplete" if scored > 0 else "unavailable") if score is None else None,
        explanation=f"{_COMBINE_LABELS[method]} of {scored} of {len(turn_results)} turn scores",
        metadata={
            "scope": scope_metadata,
            "turns": [
                {
                    "turn_id": turn.turn_id,
                    "score": turn.result.score,
                    **({"label": turn.result.label} if turn.result.label else {}),
                }
                for turn in turn_results
            ],
        },
    )


RunEvaluate = Callable[[EvaluatorParams], Awaitable[EvaluationResult]]
RunInSpan = Callable[[Callable[[], Awaitable[TranscriptEvaluation]]], Awaitable[TranscriptEvaluation]]


async def evaluate_transcript(
    *,
    evaluator: object,
    example: ExampleWithId,
    transcript: Transcript,
    run_evaluate: RunEvaluate,
    run_in_span: RunInSpan,
    evaluation_scope: object,
) -> ScopedEvaluation:
    """Grade a multi-turn transcript with one evaluator at its scope.

    The final turn and the whole conversation are graded once; `summed` and `turn` grade every
    selected turn and combine the values, keeping each turn's result for the turn-scores
    stream. Evaluators with `evaluate_transcript` grade the whole transcript in one call.
    `evaluation_scope` is shared by every evaluator of one (example, repetition), so evaluators
    that batch one request across evaluators can share it.
    """
    config, name = resolve_evaluator_scope(evaluator)
    metadata = example.metadata or {}

    evaluate_whole: Callable[[TranscriptEvaluatorParams], Awaitable[TranscriptEvaluation]] | None = getattr(
        evaluator, "evaluate_transcript", None
    )
    if evaluate_whole is not None:
        params = TranscriptEvaluatorParams(
            input=example.input,
            transcript=transcript,
            expected=example.output,
            metadata=metadata,
            scope=config.to_scope_config(),
            _evaluation_scope=evaluation_scope,
        )
        whole = evaluate_whole
        evaluation = await run_in_span(lambda: whole(params))
        return ScopedEvaluation(
            name=name, config=config, result=evaluation.result, turn_results=evaluation.turn_results
        )

    turns = select_turns(transcript, config)

    async def evaluate_turn(turn: TranscriptTurn, scope: EvaluatorScope) -> EvaluationResult:
        return await run_evaluate(
            EvaluatorParams(
                input=_to_turn_input(example.input, turn),
                output=to_turn_output(turn),
                expected=to_evaluator_expected(example.output, scope, turn.id),
                metadata=metadata,
                trace_id=turn.trace_ids[-1] if turn.trace_ids else None,
            )
        )

    # A failed run has no final turn or complete conversation to grade.
    failure = transcript.failure
    unavailable = EvaluationResult(
        score=None,
        label="unavailable",
        explanation=(
            f"The run failed during {failure.phase} before its final turn completed"
            if failure
            else "The run did not complete its final turn"
        ),
    )

    if config.scope == "conversation":
        if not turns:
            return ScopedEvaluation(name=name, config=config, result=unavailable)
        output = to_conversation_output(transcript)
        result = await run_evaluate(
            EvaluatorParams(
                input=example.input,
                output=output,
                expected=to_evaluator_expected(example.output, "conversation"),
                metadata=metadata,
                trace_id=output["traceId"],
            )
        )
        return ScopedEvaluation(name=name, config=config, result=result)

    if config.scope == "final_turn":
        if not turns:
            return ScopedEvaluation(name=name, config=config, result=unavailable)
        return ScopedEvaluation(name=name, config=config, result=await evaluate_turn(turns[0], "final_turn"))

    semaphore = asyncio.Semaphore(TURN_CONCURRENCY)

    async def grade(turn: TranscriptTurn) -> TurnEvaluationResult:
        async with semaphore:
            turn_result = await evaluate_turn(turn, config.scope)
        return TurnEvaluationResult(
            conversation_id=turn.conversation_id,
            turn_id=turn.id,
            turn_index=turn.index,
            trace_ids=list(turn.trace_ids),
            result=turn_result,
        )

    turn_results = list(await asyncio.gather(*(grade(turn) for turn in turns)))
    return ScopedEvaluation(
        name=name,
        config=config,
        result=_combine_results(turn_results, config),
        turn_results=turn_results,
    )


@dataclass(frozen=True)
class CoverageGap:
    label: str
    # Whether the gap fails the run: multi-turn runs, and runs that never produced a result.
    multi_turn: bool


@dataclass(frozen=True)
class CoverageReport:
    missing_scores: list[CoverageGap]
    failed_transcripts: list[str]


def find_uncovered_runs(
    *,
    runs: Mapping[str, RunData],
    evaluation_runs: list[EvaluationRun],
    expected_run_count: int,
) -> CoverageReport:
    """Find runs that produced no result or that no evaluator scored.

    Multi-turn runs whose transcript records a failure are reported apart: the failure is their result.
    """
    scored_runs = {
        evaluation_run.experiment_run_id
        for evaluation_run in evaluation_runs
        if evaluation_run.result is not None and isinstance(evaluation_run.result.score, (int, float))
    }
    missing_scores: list[CoverageGap] = []
    failed_transcripts: list[str] = []

    for run_key, run in runs.items():
        label = f"example {run.example_index} repetition {run.repetition}"
        transcript = to_transcript(run.output)
        if transcript is not None and transcript.failure is not None:
            failed_transcripts.append(f"{label} ({transcript.failure.phase})")
            continue
        if run_key not in scored_runs:
            missing_scores.append(CoverageGap(label=label, multi_turn=transcript is not None))

    missing_runs = expected_run_count - len(runs)
    if missing_runs > 0:
        missing_scores.append(CoverageGap(label=f"{missing_runs} run(s) without a result", multi_turn=True))

    return CoverageReport(missing_scores=missing_scores, failed_transcripts=failed_transcripts)


__all__ = [
    "CoverageGap",
    "CoverageReport",
    "ScopedEvaluation",
    "evaluate_transcript",
    "find_uncovered_runs",
    "resolve_evaluator_scope",
    "to_conversation_output",
    "to_evaluator_expected",
    "to_turn_output",
]
