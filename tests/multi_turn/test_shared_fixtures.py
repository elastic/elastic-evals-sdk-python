# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Runs the multi-turn fixtures shared with Kibana's `@kbn/evals-runner`, case by case as its TS test does."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter

from elastic_evals.multi_turn import (
    EvaluatorScope,
    EvaluatorScopeConfig,
    MultiTurnExampleInput,
    MultiTurnExampleOutput,
    Transcript,
    combine_turn_values,
    compose_scoped_score_name,
    derive_score_name,
    get_example_conversations,
    is_transcript,
    resolve_expected,
    resolve_scope_config,
    select_turns,
)

FIXTURES = Path(__file__).parent.parent / "fixtures" / "multi_turn"
_SCOPE = TypeAdapter(EvaluatorScope)


def _load(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text())


EXAMPLES = _load("examples.json")
EXPECTED_SELECTION = _load("expected_selection.json")
TURN_SELECTION = _load("turn_selection.json")
SCORE_NAMING = _load("score_naming.json")
COMBINE = _load("combine.json")


def _cases(fixture: dict[str, Any]) -> list[Any]:
    return [pytest.param(case, id=case["description"]) for case in fixture["cases"]]


def _transcript(name: str) -> Transcript:
    return Transcript.model_validate(EXAMPLES["transcripts"][name])


def _resolve_config(case: dict[str, Any]) -> Any:
    return resolve_scope_config(
        default_scope=_SCOPE.validate_python(case["default_scope"]) if "default_scope" in case else None,
        override=EvaluatorScopeConfig.model_validate(case["scope"]) if "scope" in case else None,
    )


@pytest.mark.parametrize("name", list(EXAMPLES["examples"]))
def test_example_matches_the_dataset_schemas(name: str) -> None:
    example = EXAMPLES["examples"][name]
    parsed_input = MultiTurnExampleInput.model_validate(example["input"])
    MultiTurnExampleOutput.model_validate(example["output"])
    assert len(get_example_conversations(parsed_input)) > 0


@pytest.mark.parametrize("name", list(EXAMPLES["transcripts"]))
def test_transcript_is_valid(name: str) -> None:
    assert is_transcript(_transcript(name))
    assert is_transcript(EXAMPLES["transcripts"][name])


@pytest.mark.parametrize("case", _cases(EXPECTED_SELECTION))
def test_expected_answer_selection(case: dict[str, Any]) -> None:
    output = EXAMPLES["examples"][case["example"]]["output"]
    scope = _SCOPE.validate_python(case["scope"])
    assert resolve_expected(output=output, scope=scope, turn_id=case.get("turn_id")) == case["expected"]


@pytest.mark.parametrize("case", _cases(TURN_SELECTION))
def test_turn_selection(case: dict[str, Any]) -> None:
    config = _resolve_config(case)
    transcript = _transcript(case["transcript"])

    if "expected_error" in case:
        with pytest.raises(ValueError, match=case["expected_error"]):
            select_turns(transcript, config)
        return
    assert [turn.id for turn in select_turns(transcript, config)] == case["expected_turn_ids"]


@pytest.mark.parametrize("case", _cases(SCORE_NAMING))
def test_score_naming(case: dict[str, Any]) -> None:
    default_scope = _SCOPE.validate_python(case["default_scope"]) if "default_scope" in case else None
    config = _resolve_config(case)
    derived_name = derive_score_name(evaluator_name=case["evaluator_name"], default_scope=default_scope, config=config)

    def compose() -> str:
        return compose_scoped_score_name(
            evaluator_name=case["evaluator_name"],
            derived_name=derived_name,
            score_name=case.get("sub_score") or case["evaluator_name"],
        )

    if "expected_error" in case:
        with pytest.raises(ValueError, match=case["expected_error"]):
            compose()
        return
    assert compose() == case["expected_name"]


@pytest.mark.parametrize("case", _cases(COMBINE))
def test_combining_turn_values(case: dict[str, Any]) -> None:
    assert combine_turn_values(case["values"], case["method"]) == case["expected"]
