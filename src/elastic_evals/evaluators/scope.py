# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Changing what an evaluator grades in multi-turn examples."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from elastic_evals.multi_turn.models import EvaluatorScope, EvaluatorScopeConfig, TurnScoreCombine
from elastic_evals.types import EvaluationResult, Evaluator, EvaluatorParams


class ScopedEvaluator:
    """An evaluator graded at a scope chosen by the suite; every other attribute is the wrapped evaluator's."""

    def __init__(self, evaluator: Evaluator, scope: EvaluatorScopeConfig) -> None:
        self._evaluator = evaluator
        self.scope = scope
        self.name = evaluator.name
        self.kind = evaluator.kind

    def __getattr__(self, attribute: str) -> Any:
        return getattr(self._evaluator, attribute)

    async def evaluate(self, params: EvaluatorParams) -> EvaluationResult:
        return await self._evaluator.evaluate(params)


def with_scope(
    evaluator: Evaluator,
    scope: EvaluatorScope,
    combine: TurnScoreCombine | None = None,
    turns: Sequence[str] | None = None,
) -> Evaluator:
    """Change what an evaluator grades in multi-turn examples, for example every turn instead of the final one.

    A changed scope, combine rule (`min` for the lowest turn score) or turn list gives the score
    a derived name such as `groundedness (per turn, lowest)`, so it is never compared with a
    baseline graded differently. Single-turn outputs are graded as before.
    """
    return ScopedEvaluator(
        evaluator,
        EvaluatorScopeConfig(scope=scope, combine=combine, turn_ids=list(turns) if turns else None),
    )


__all__ = ["ScopedEvaluator", "with_scope"]
