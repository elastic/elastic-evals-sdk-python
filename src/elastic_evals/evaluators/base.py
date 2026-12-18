# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Shared evaluator helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Awaitable, Callable

from elastic_evals.multi_turn.models import EvaluatorScope
from elastic_evals.types import (
    Direction,
    EvaluationResult,
    EvaluatorKind,
    EvaluatorParams,
    check_kind,
)


@dataclass
class SimpleEvaluator:
    name: str
    kind: EvaluatorKind
    direction: Direction | None
    # What the evaluator grades in multi-turn examples; None means the final turn.
    default_scope: EvaluatorScope | None
    _evaluate: Callable[[EvaluatorParams], Awaitable[EvaluationResult]]

    def __init__(
        self,
        name: str,
        kind: EvaluatorKind,
        evaluate: Callable[[EvaluatorParams], Awaitable[EvaluationResult]],
        direction: Direction | None = None,
        default_scope: EvaluatorScope | None = None,
    ) -> None:
        self.name = name
        self.kind = check_kind(kind)
        self.direction = direction
        self.default_scope = default_scope
        self._evaluate = evaluate

    async def evaluate(self, params: EvaluatorParams) -> EvaluationResult:
        return await self._evaluate(params)
