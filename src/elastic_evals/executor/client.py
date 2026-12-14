# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Experiment execution client for elastic-evals."""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import socket
import uuid
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from elastic_evals.api import KibanaDatasetsClient, KibanaEvaluatorsClient, compute_dataset_id
from elastic_evals.api.scores_client import KibanaScoresClient
from elastic_evals.config import ElasticEvalsConfig
from elastic_evals.datasets import InMemoryDatasetStore, KibanaDatasetStore
from elastic_evals.executor.transcripts import evaluate_transcript, find_uncovered_runs, resolve_evaluator_scope
from elastic_evals.export import InMemoryScoreStore, KibanaScoreStore
from elastic_evals.export.ci_metadata import get_buildkite_metadata
from elastic_evals.export.git_metadata import get_git_metadata
from elastic_evals.inference import KibanaInferenceClient
from elastic_evals.multi_turn.models import RunKey, Transcript
from elastic_evals.multi_turn.rules import to_transcript
from elastic_evals.tracing import get_current_trace_id, init_tracing, with_evaluator_span, with_task_span
from elastic_evals.types import (
    DatasetStore,
    EvaluationDataset,
    EvaluationResult,
    EvaluationRun,
    Evaluator,
    EvaluatorParams,
    ExampleResult,
    ExampleWithId,
    ExperimentTaskContext,
    RanExperiment,
    RunContext,
    RunData,
    ScoreStore,
    TaskOutput,
    TranscriptEvaluation,
    TurnEvaluationResult,
    check_kind,
)
from elastic_evals.utils.logging import (
    log,
    log_evaluation_start,
    log_evaluator_complete,
    log_evaluator_error,
    log_evaluator_start,
    log_experiment_complete,
    log_experiment_start,
    log_results_url,
    log_task_execution,
)

ExperimentTask = Callable[..., Awaitable[TaskOutput]]
"""`task(example)`, or `task(example, context)` to receive the `ExperimentTaskContext` with the run key."""


class ElasticEvalsClient:
    """Runs experiments: calls the task, runs evaluators, and hands results to a score store.

    Where examples come from and where scores go are pluggable. By default both are Kibana,
    built lazily from `config` on first use. Pass `dataset_store` / `score_store` to replace
    either, or use `ElasticEvalsClient.local` for a fully in-memory run.
    """

    def __init__(
        self,
        config: ElasticEvalsConfig,
        logger: logging.Logger | None = None,
        *,
        dataset_store: DatasetStore | None = None,
        score_store: ScoreStore | None = None,
    ) -> None:
        self.config = config
        self._logger = logger or log
        self._experiments: list[RanExperiment] = []
        self._inference_client: KibanaInferenceClient | None = None
        self._evaluators_client: KibanaEvaluatorsClient | None = None
        self._dataset_store = dataset_store
        self._score_store = score_store
        # Only the default Kibana store has a results page worth linking to.
        self._log_kibana_results_url = score_store is None

    @classmethod
    def local(cls, config: ElasticEvalsConfig, logger: logging.Logger | None = None) -> ElasticEvalsClient:
        """Client that runs entirely in memory: no Kibana calls and no connector required."""
        return cls(config, logger, dataset_store=InMemoryDatasetStore(), score_store=InMemoryScoreStore())

    @property
    def dataset_store(self) -> DatasetStore:
        if self._dataset_store is None:
            self._dataset_store = KibanaDatasetStore(
                KibanaDatasetsClient(kibana_url=self.config.kibana_url, api_key=self.config.kibana_api_key)
            )
        return self._dataset_store

    @property
    def score_store(self) -> ScoreStore:
        if self._score_store is None:
            self._score_store = KibanaScoreStore(
                KibanaScoresClient(kibana_url=self.config.kibana_url, api_key=self.config.kibana_api_key)
            )
        return self._score_store

    def get_inference_client(self) -> KibanaInferenceClient:
        if self._inference_client is None:
            connector_id = self.config.evaluator_connector_id or self.config.connector_id
            if not connector_id:
                raise ValueError(
                    "An inference connector is required for LLM calls: set ElasticEvalsConfig.connector_id "
                    "or evaluator_connector_id (env CONNECTOR_ID / EVALUATION_CONNECTOR_ID)."
                )
            self._inference_client = KibanaInferenceClient(
                kibana_url=self.config.kibana_url,
                connector_id=connector_id,
                api_key=self.config.kibana_api_key,
            )
        return self._inference_client

    def get_evaluators_client(self) -> KibanaEvaluatorsClient:
        if self._evaluators_client is None:
            self._evaluators_client = KibanaEvaluatorsClient(
                kibana_url=self.config.kibana_url,
                api_key=self.config.kibana_api_key,
            )
        return self._evaluators_client

    async def run_experiment(
        self,
        *,
        dataset: EvaluationDataset,
        task: ExperimentTask,
        evaluators: Sequence[Evaluator],
        experiment_name: str | None = None,
        metadata: dict[str, Any] | None = None,
        concurrency: int | None = None,
    ) -> RanExperiment:
        """Run `task` over every example of `dataset`, evaluate each output, and store the scores.

        `metadata` is kept on the returned `RanExperiment` only; the Kibana scores API has no
        field for it. The run-level facts Kibana does record come from `config`: `suite_id`,
        `model`, `repetitions` and `git`.
        """
        init_tracing(self.config.tracing)
        run_concurrency = max(1, concurrency or self.config.concurrency)
        semaphore = asyncio.Semaphore(run_concurrency)
        dataset_id = compute_dataset_id(dataset.name)
        experiment_id = str(uuid.uuid4())
        repetitions = self.config.repetitions
        git_metadata = self.config.git or get_git_metadata()
        context = RunContext(
            run_id=self.config.run_id,
            experiment_id=experiment_id,
            experiment_name=experiment_name,
            suite_id=self.config.suite_id,
            dataset_id=dataset_id,
            dataset_name=dataset.name,
            repetitions=repetitions,
            hostname=socket.gethostname(),
            model=self.config.model,
            connector_id=self.config.connector_id,
            evaluator_connector_id=self.config.evaluator_connector_id,
            git_branch=git_metadata.branch,
            git_commit_sha=git_metadata.commit_sha,
            ci=get_buildkite_metadata(),
        )

        for evaluator in evaluators:
            check_kind(evaluator.kind)
        examples = await self.dataset_store.resolve(dataset)

        runs: dict[str, RunData] = {}
        evaluation_runs: list[EvaluationRun] = []

        log_experiment_start(self._logger, self.config.run_id, dataset.name, len(evaluators), run_concurrency)

        task_accepts_context = _accepts_context(task)
        task_model = str((self.config.model or {}).get("id") or "unknown")

        async def run_example(example: ExampleWithId, example_index: int, repetition: int) -> None:
            async with semaphore:
                run_key = f"{example_index}-{repetition}-{uuid.uuid4()}"
                log_task_execution(self._logger, dataset_id, example_index, repetition)
                task_context = ExperimentTaskContext(
                    example_index=example_index,
                    repetition=repetition,
                    run_key=RunKey(
                        execution_id=self.config.run_id,
                        model=task_model,
                        example_id=example.id,
                        repetition=repetition,
                    ),
                )

                async def task_runner() -> TaskOutput:
                    if task_accepts_context:
                        return await task(example, task_context)
                    return await task(example)

                task_output, task_trace_id = await with_task_span("task", {}, task_runner)

                if isinstance(task_output, dict):
                    task_trace_id = task_output.pop("_interaction_trace_id", task_trace_id)
                transcript = to_transcript(task_output)

                runs[run_key] = RunData(
                    example_index=example_index,
                    repetition=repetition,
                    input=example.input,
                    expected=example.output,
                    metadata=example.metadata or {},
                    output=transcript if transcript is not None else task_output,
                    trace_id=task_trace_id,
                )

                log_evaluation_start(self._logger, example_index, repetition, len(evaluators))

                params = EvaluatorParams(
                    input=example.input,
                    output=task_output,
                    expected=example.output,
                    metadata=example.metadata,
                    trace_id=task_trace_id,
                )

                example_evaluation_runs: list[EvaluationRun] = []
                for evaluator in evaluators:
                    log_evaluator_start(self._logger, evaluator.name, example_index, repetition)

                    score_name = evaluator.name
                    turn_results: list[TurnEvaluationResult] | None = None
                    if transcript is not None:
                        score_name, result, eval_trace_id, turn_results = await self._evaluate_transcript(
                            evaluator=evaluator,
                            example=example,
                            transcript=transcript,
                            example_index=example_index,
                            repetition=repetition,
                            evaluation_scope=params._evaluation_scope,
                        )
                    else:
                        try:
                            result, eval_trace_id = await with_evaluator_span(
                                evaluator.name, {}, functools.partial(evaluator.evaluate, params)
                            )
                        except Exception as exc:
                            log_evaluator_error(self._logger, evaluator.name, example_index, repetition, exc)
                            result = _error_result(exc)
                            eval_trace_id = None
                    evaluation_run = EvaluationRun(
                        name=score_name,
                        result=result,
                        example_index=example_index,
                        repetition_index=repetition,
                        experiment_run_id=run_key,
                        trace_id=eval_trace_id or get_current_trace_id(),
                        example_id=example.id,
                        kind=evaluator.kind,
                        direction=result.direction or getattr(evaluator, "direction", None),
                        turn_results=turn_results,
                    )
                    evaluation_runs.append(evaluation_run)
                    example_evaluation_runs.append(evaluation_run)
                    log_evaluator_complete(self._logger, evaluator.name, example_index, repetition)

                await self.score_store.write(
                    ExampleResult(
                        context=context,
                        example=example,
                        example_index=example_index,
                        repetition=repetition,
                        task_run=runs[run_key],
                        evaluation_runs=example_evaluation_runs,
                    )
                )

        jobs: list[Awaitable[None]] = []
        for rep in range(repetitions):
            for example_index, example in enumerate(examples):
                jobs.append(run_example(example, example_index, rep))

        await asyncio.gather(*jobs)
        if evaluators:
            self._check_coverage(
                experiment_name or dataset.name,
                runs=runs,
                evaluation_runs=evaluation_runs,
                expected_run_count=len(examples) * repetitions,
            )
        log_experiment_complete(self._logger, experiment_id)
        if self._log_kibana_results_url:
            log_results_url(self._logger, self.config.kibana_url, self.config.run_id)

        experiment_metadata: dict[str, Any] = {"run_id": self.config.run_id}
        if metadata:
            experiment_metadata.update(metadata)
        if self.config.model is not None:
            experiment_metadata["model"] = self.config.model

        ran_experiment = RanExperiment(
            id=experiment_id,
            dataset_id=dataset_id,
            dataset_name=dataset.name,
            dataset_description=dataset.description,
            runs=runs,
            evaluation_runs=evaluation_runs,
            experiment_metadata=experiment_metadata,
        )
        self._experiments.append(ran_experiment)
        return ran_experiment

    async def get_ran_experiments(self) -> list[RanExperiment]:
        return self._experiments

    async def _evaluate_transcript(
        self,
        *,
        evaluator: Evaluator,
        example: ExampleWithId,
        transcript: Transcript,
        example_index: int,
        repetition: int,
        evaluation_scope: object,
    ) -> tuple[str, EvaluationResult, str | None, list[TurnEvaluationResult] | None]:
        """Grade a transcript at the evaluator's scope; returns the score name, result, trace id and turn results."""
        first_trace_id: str | None = None

        async def run_evaluate(turn_params: EvaluatorParams) -> EvaluationResult:
            nonlocal first_trace_id
            try:
                turn_result, trace_id = await with_evaluator_span(
                    evaluator.name, {}, functools.partial(evaluator.evaluate, turn_params)
                )
            except Exception as exc:
                log_evaluator_error(self._logger, evaluator.name, example_index, repetition, exc)
                return _error_result(exc)
            first_trace_id = first_trace_id or trace_id
            return turn_result

        async def run_in_span(
            fn: Callable[[], Awaitable[TranscriptEvaluation]],
        ) -> TranscriptEvaluation:
            nonlocal first_trace_id
            evaluation, trace_id = await with_evaluator_span(evaluator.name, {}, fn)
            first_trace_id = first_trace_id or trace_id
            return evaluation

        try:
            scoped = await evaluate_transcript(
                evaluator=evaluator,
                example=example,
                transcript=transcript,
                run_evaluate=run_evaluate,
                run_in_span=run_in_span,
                evaluation_scope=evaluation_scope,
            )
        except Exception as exc:
            log_evaluator_error(self._logger, evaluator.name, example_index, repetition, exc)
            _, score_name = resolve_evaluator_scope(evaluator)
            return score_name, _error_result(exc), first_trace_id, None
        return scoped.name, scoped.result, first_trace_id, scoped.turn_results

    def _check_coverage(
        self,
        experiment_name: str,
        *,
        runs: dict[str, RunData],
        evaluation_runs: list[EvaluationRun],
        expected_run_count: int,
    ) -> None:
        report = find_uncovered_runs(runs=runs, evaluation_runs=evaluation_runs, expected_run_count=expected_run_count)
        single_turn_gaps = [gap.label for gap in report.missing_scores if not gap.multi_turn]
        multi_turn_gaps = [gap.label for gap in report.missing_scores if gap.multi_turn]
        if single_turn_gaps:
            self._logger.warning(
                'Experiment "%s": %d run(s) got no score from any evaluator: %s',
                experiment_name,
                len(single_turn_gaps),
                ", ".join(single_turn_gaps),
            )
        if report.failed_transcripts:
            self._logger.warning(
                'Experiment "%s": %d multi-turn run(s) recorded a failure: %s',
                experiment_name,
                len(report.failed_transcripts),
                ", ".join(report.failed_transcripts),
            )
        if multi_turn_gaps:
            raise CoverageError(
                f'Coverage check failed for experiment "{experiment_name}": {len(multi_turn_gaps)} run(s) '
                f"produced no result or no score: {', '.join(multi_turn_gaps)}"
            )


class CoverageError(RuntimeError):
    """Raised when a multi-turn run produced no result or no score and recorded no failure."""


def _error_result(exc: BaseException) -> EvaluationResult:
    return EvaluationResult(score=None, label="error", explanation=f"{type(exc).__name__}: {exc}")


def _accepts_context(task: Callable[..., Any]) -> bool:
    """Whether a task takes a second `context` argument, so `task(example)` tasks keep working."""
    try:
        signature = inspect.signature(task)
    except (TypeError, ValueError):
        return False
    positional = 0
    for parameter in signature.parameters.values():
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            return True
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            positional += 1
    return positional >= 2
