# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Adapters for evaluators registered in Kibana."""

from __future__ import annotations

import asyncio
import logging
import re
import weakref
from dataclasses import dataclass
from typing import Any, Sequence

from elastic_evals.api.constants import MAX_EVALUATORS_PER_REQUEST
from elastic_evals.api.evaluators_client import KibanaEvaluatorsClient
from elastic_evals.api.evaluators_models import (
    EvaluateEvaluatorConfig,
    EvaluateRequest,
    EvaluateResponse,
    EvaluateResult,
    EvaluationInstrumentation,
    EvaluationSubject,
    EvaluationTrace,
    EvaluatorScore,
    InstrumentationProfile,
    MultiTurnEvaluationSubject,
    MultiTurnEvaluationSubjectTurn,
)
from elastic_evals.evaluators.base import SimpleEvaluator
from elastic_evals.multi_turn.models import EvaluatorScope
from elastic_evals.multi_turn.rules import get_transcript_turns
from elastic_evals.types import (
    EvaluationResult,
    Evaluator,
    EvaluatorKind,
    EvaluatorParams,
    TranscriptEvaluation,
    TranscriptEvaluatorParams,
    TurnEvaluationResult,
    check_kind,
)

_TRACE_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$", re.IGNORECASE)
MAX_SUBJECT_TURN_TRACE_IDS = 20


@dataclass(frozen=True)
class KibanaSubScore:
    key: str
    evaluator_name: str


@dataclass(frozen=True)
class KibanaEvaluatorConfig:
    name: str
    kind: EvaluatorKind
    version: str | None = None
    connector_id: str | None = None
    sub_scores: Sequence[KibanaSubScore] = ()
    # What the evaluator grades in multi-turn examples by default, matching its Kibana definition:
    # `summed` for trace metrics such as latency, else the final turn.
    default_scope: EvaluatorScope | None = None

    def __post_init__(self) -> None:
        check_kind(self.kind)


@dataclass(frozen=True)
class _ScoreSelector:
    config: KibanaEvaluatorConfig
    key: str | None
    evaluator_name: str


@dataclass(frozen=True)
class _CachedEvaluation:
    request_key: str
    task: asyncio.Task[EvaluateResponse]


class _EvaluationBatch:
    def __init__(
        self,
        *,
        client: KibanaEvaluatorsClient,
        configs: Sequence[KibanaEvaluatorConfig],
        instrumentation_profile: InstrumentationProfile,
    ) -> None:
        self._client = client
        self._configs = tuple(configs)
        self._instrumentation_profile = instrumentation_profile
        self._evaluations: weakref.WeakKeyDictionary[object, _CachedEvaluation] = weakref.WeakKeyDictionary()
        self._transcript_evaluations: weakref.WeakKeyDictionary[object, dict[str, asyncio.Task[EvaluateResponse]]] = (
            weakref.WeakKeyDictionary()
        )
        self._lock = asyncio.Lock()

    async def evaluate(self, params: EvaluatorParams) -> EvaluateResponse:
        trace_id = _trace_id(params)
        if not trace_id:
            raise ValueError("A trace ID is required for Kibana evaluators")

        request = self._build_request(params, trace_id)
        request_key = request.model_dump_json(exclude_none=True)
        scope = params._evaluation_scope

        async with self._lock:
            cached = self._evaluations.get(scope)
            if cached is None or cached.request_key != request_key:
                cached = _CachedEvaluation(
                    request_key=request_key,
                    task=asyncio.create_task(self._client.evaluate(request)),
                )
                self._evaluations[scope] = cached

        try:
            return await asyncio.shield(cached.task)
        except Exception:
            async with self._lock:
                current = self._evaluations.get(scope)
                if current is cached:
                    del self._evaluations[scope]
            raise

    def build_transcript_subject(self, params: TranscriptEvaluatorParams) -> MultiTurnEvaluationSubject | None:
        """Build the multi-turn subject for a transcript, or None when no turn has a trace.

        Turns without a trace can't be read by Kibana, so they are left out. Turn steps are
        dropped from the transcript copy, since Kibana reads them from the traces.
        """
        expected = params.expected if isinstance(params.expected, dict) else {}
        expected_turns = expected.get("turns")
        expected_by_turn = {
            entry.get("id"): entry.get("expected")
            for entry in (expected_turns if isinstance(expected_turns, list) else [])
            if isinstance(entry, dict)
        }
        example_reference_data = {key: value for key, value in expected.items() if key != "turns"}

        turns: list[MultiTurnEvaluationSubjectTurn] = []
        for turn in get_transcript_turns(params.transcript):
            trace_ids = [trace_id for trace_id in turn.trace_ids if _TRACE_ID_PATTERN.match(trace_id)]
            if not trace_ids:
                continue
            turns.append(
                MultiTurnEvaluationSubjectTurn(
                    turn_id=turn.id,
                    conversation_id=turn.conversation_id,
                    trace_ids=trace_ids[:MAX_SUBJECT_TURN_TRACE_IDS],
                    reference_data={"expected": expected_by_turn[turn.id]} if turn.id in expected_by_turn else None,
                )
            )
        if not turns:
            return None

        transcript = params.transcript
        return MultiTurnEvaluationSubject(
            turns=turns,
            reference_data=example_reference_data or None,
            scope=params.scope,
            transcript=transcript.model_copy(
                update={
                    "conversations": [
                        conversation.model_copy(
                            update={"turns": [turn.model_copy(update={"steps": None}) for turn in conversation.turns]}
                        )
                        for conversation in transcript.conversations
                    ]
                }
            ),
            instrumentation=EvaluationInstrumentation(profile=self._instrumentation_profile),
        )

    async def evaluate_transcript(
        self, params: TranscriptEvaluatorParams, subject: MultiTurnEvaluationSubject
    ) -> EvaluateResponse:
        """One `_evaluate` call per transcript and scope, shared by every evaluator of the batch."""
        request = EvaluateRequest(subject=subject, evaluators=self._evaluator_configs())
        request_key = request.model_dump_json(exclude_none=True)
        scope = params._evaluation_scope

        async with self._lock:
            by_request = self._transcript_evaluations.get(scope)
            if by_request is None:
                by_request = {}
                self._transcript_evaluations[scope] = by_request
            cached = by_request.get(request_key)
            if cached is None:
                cached = asyncio.create_task(self._client.evaluate(request))
                by_request[request_key] = cached

        try:
            return await asyncio.shield(cached)
        except Exception:
            async with self._lock:
                if by_request.get(request_key) is cached:
                    del by_request[request_key]
            raise

    def _evaluator_configs(self) -> list[EvaluateEvaluatorConfig]:
        return [
            EvaluateEvaluatorConfig(name=config.name, version=config.version, connector_id=config.connector_id)
            for config in self._configs
        ]

    def _build_request(self, params: EvaluatorParams, trace_id: str) -> EvaluateRequest:
        reference_data: dict[str, Any] | None
        if params.expected is None:
            reference_data = None
        elif isinstance(params.expected, dict):
            reference_data = params.expected
        else:
            reference_data = {"expected": params.expected}

        return EvaluateRequest(
            subject=EvaluationSubject(
                traces=[
                    EvaluationTrace(
                        trace_id=trace_id,
                        reference_data=reference_data,
                    )
                ],
                instrumentation=EvaluationInstrumentation(
                    profile=self._instrumentation_profile,
                ),
            ),
            evaluators=[
                EvaluateEvaluatorConfig(
                    name=config.name,
                    version=config.version,
                    connector_id=config.connector_id,
                )
                for config in self._configs
            ],
        )


def _trace_id(params: EvaluatorParams) -> str | None:
    if params.trace_id:
        return params.trace_id
    if not isinstance(params.output, dict):
        return None
    trace_id = (
        params.output.get("_interaction_trace_id") or params.output.get("traceId") or params.output.get("trace_id")
    )
    return trace_id if isinstance(trace_id, str) and trace_id else None


def _error_result(message: str, *, result: EvaluateResult | None = None) -> EvaluationResult:
    metadata: dict[str, Any] = {}
    if result is not None:
        metadata["evaluator"] = result.evaluator.model_dump(exclude_none=True)
        if result.error and result.error.code:
            metadata["error_code"] = result.error.code
    return EvaluationResult(
        score=None,
        label="error",
        explanation=message,
        metadata=metadata or None,
    )


def _find_result(response: EvaluateResponse, config: KibanaEvaluatorConfig) -> EvaluateResult | None:
    for result in response.results:
        if result.evaluator.name != config.name:
            continue
        if config.version is not None and result.evaluator.version != config.version:
            continue
        return result
    return None


def _build_selectors(configs: Sequence[KibanaEvaluatorConfig]) -> list[_ScoreSelector]:
    selectors: list[_ScoreSelector] = []
    evaluator_names: set[str] = set()
    for config in configs:
        if config.sub_scores:
            outputs: Sequence[tuple[str | None, str]] = tuple(
                (sub_score.key, sub_score.evaluator_name) for sub_score in config.sub_scores
            )
        else:
            outputs = ((None, config.name),)
        for key, evaluator_name in outputs:
            if evaluator_name in evaluator_names:
                raise ValueError(f'Duplicate evaluator name "{evaluator_name}"')
            evaluator_names.add(evaluator_name)
            selectors.append(
                _ScoreSelector(
                    config=config,
                    key=key,
                    evaluator_name=evaluator_name,
                )
            )
    return selectors


def _validate_configs(configs: Sequence[KibanaEvaluatorConfig]) -> None:
    if not configs:
        raise ValueError("At least one Kibana evaluator is required")
    if len(configs) > MAX_EVALUATORS_PER_REQUEST:
        raise ValueError(f"Kibana supports at most {MAX_EVALUATORS_PER_REQUEST} evaluators per request")

    names: set[str] = set()
    for config in configs:
        if config.name in names:
            raise ValueError(f'Duplicate Kibana evaluator "{config.name}"')
        if config.kind == "llm" and not config.connector_id:
            raise ValueError(f'connector_id is required for LLM evaluator "{config.name}"')
        names.add(config.name)


def kibana_evaluators(
    configs: Sequence[KibanaEvaluatorConfig],
    *,
    client: KibanaEvaluatorsClient,
    instrumentation_profile: InstrumentationProfile = "elastic-inference",
    log: logging.Logger | None = None,
) -> list[Evaluator]:
    """Create Python evaluators backed by one Kibana request per evaluation.

    For multi-turn transcripts the evaluators send the multi-turn subject instead: one
    `_evaluate` call per transcript and scope, shared by every evaluator of the batch, with
    Kibana applying the scope and returning per-turn results.
    """
    _validate_configs(configs)
    immutable_configs = tuple(configs)
    selectors = _build_selectors(immutable_configs)
    batch = _EvaluationBatch(
        client=client,
        configs=immutable_configs,
        instrumentation_profile=instrumentation_profile,
    )
    logger = log or logging.getLogger(__name__)
    return [_KibanaEvaluator(selector, batch=batch, logger=logger) for selector in selectors]


class _KibanaEvaluator(SimpleEvaluator):
    def __init__(self, selector: _ScoreSelector, *, batch: _EvaluationBatch, logger: logging.Logger) -> None:
        super().__init__(
            name=selector.evaluator_name,
            kind=selector.config.kind,
            evaluate=self._evaluate_trace,
            default_scope=selector.config.default_scope,
        )
        self._selector = selector
        self._batch = batch
        self._logger = logger

    async def _evaluate_trace(self, params: EvaluatorParams) -> EvaluationResult:
        if not _trace_id(params):
            return EvaluationResult(
                score=None,
                label="unavailable",
                explanation=f"No trace ID available for {self._selector.evaluator_name} evaluation",
            )
        response = await self._batch.evaluate(params)
        selected = self._select(response)
        if isinstance(selected, EvaluationResult):
            return selected
        result, score = selected
        return _to_evaluation_result(score, result)

    async def evaluate_transcript(self, params: TranscriptEvaluatorParams) -> TranscriptEvaluation:
        subject = self._batch.build_transcript_subject(params)
        if subject is None:
            return TranscriptEvaluation(
                result=EvaluationResult(
                    score=None, label="unavailable", explanation="No turn of the transcript has a trace"
                )
            )
        response = await self._batch.evaluate_transcript(params, subject)
        selected = self._select(response)
        if isinstance(selected, EvaluationResult):
            return TranscriptEvaluation(result=selected)
        result, score = selected

        trace_ids_by_turn = {turn.id: turn.trace_ids for turn in get_transcript_turns(params.transcript)}
        turn_results: list[TurnEvaluationResult] | None = None
        if result.turns is not None:
            turn_results = []
            for turn in result.turns:
                turn_score = self._pick_score(turn.scores)
                turn_results.append(
                    TurnEvaluationResult(
                        conversation_id=turn.conversation_id,
                        turn_id=turn.turn_id,
                        turn_index=turn.turn_index,
                        trace_ids=list(trace_ids_by_turn.get(turn.turn_id, [])),
                        result=(
                            _to_evaluation_result(turn_score, result)
                            if turn_score is not None
                            else EvaluationResult(
                                score=None,
                                label="error",
                                explanation=(
                                    turn.error.message if turn.error else f"No {self._describe()} for this turn"
                                ),
                            )
                        ),
                    )
                )
        return TranscriptEvaluation(result=_to_evaluation_result(score, result), turn_results=turn_results)

    def _describe(self) -> str:
        key = self._selector.key
        return f'score "{key}"' if key is not None else "score"

    def _pick_score(self, scores: Sequence[EvaluatorScore] | None) -> EvaluatorScore | None:
        candidates = scores or []
        key = self._selector.key
        if key is not None:
            return next((candidate for candidate in candidates if candidate.name == key), None)
        return next(iter(candidates), None)

    def _select(self, response: EvaluateResponse) -> tuple[EvaluateResult, EvaluatorScore] | EvaluationResult:
        """The evaluator's result and score in a response, or an error result."""
        config = self._selector.config
        result = _find_result(response, config)
        if result is None:
            message = f'No evaluation result returned for "{config.name}"'
            self._logger.error(message)
            return _error_result(message)

        if result.evaluator.kind != config.kind:
            message = f'Unexpected evaluator kind returned for "{config.name}"'
            self._logger.error(message)
            return _error_result(message, result=result)

        if result.status == "error":
            message = (
                result.error.message if result.error else f'Evaluator "{config.name}" failed without an error message'
            )
            self._logger.error(message)
            return _error_result(message, result=result)

        score = self._pick_score(result.scores)
        if score is None:
            message = f'No {self._describe()} returned for "{config.name}"'
            self._logger.error(message)
            return _error_result(message, result=result)
        return result, score


def _to_evaluation_result(score: EvaluatorScore, result: EvaluateResult) -> EvaluationResult:
    return EvaluationResult(
        score=score.score,
        label=score.label,
        explanation=score.explanation,
        metadata=score.metadata,
        direction=score.direction or result.evaluator.direction,
    )
