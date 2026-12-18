# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Multi-turn rules shared with the Kibana evals runner (`@kbn/evals-runner`).

The behaviour is pinned by the shared fixtures in `tests/fixtures/multi_turn`, which both
clients run, so a transcript is graded and named the same way whichever client ran it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

from pydantic import ValidationError

from elastic_evals.multi_turn.models import (
    EvaluatorScope,
    EvaluatorScopeConfig,
    MultiTurnDatasetConversation,
    MultiTurnExampleInput,
    Transcript,
    TranscriptTurn,
    TurnScoreCombine,
)

DEFAULT_CONVERSATION_ID = "default"
"""Conversation id given to the single conversation of an example that sets `input.turns`."""

MAX_EXAMPLE_TURNS = 200
"""The most turns a multi-turn example can run in total, the most an evaluation subject accepts."""

MAX_SCORE_NAME_LENGTH = 256
"""The longest score name the scores stream accepts."""

_MAX_READABLE_TURNS = 5
_MAX_READABLE_TURNS_LENGTH = 64
_READABLE_TURN_ID = re.compile(r"[A-Za-z0-9_.:-]+")

DEFAULT_EVALUATOR_SCOPE: EvaluatorScope = "final_turn"
DEFAULT_TURN_SCORE_COMBINE: TurnScoreCombine = "mean"

TurnValueCombine: TypeAlias = Literal["mean", "min", "sum"]
"""How turn values become the example score: a combine rule, or `sum` for the `summed` scope."""

_SCOPE_LABELS: dict[str, str] = {
    "final_turn": "final turn",
    "summed": "summed",
    "conversation": "conversation",
    "turn": "per turn",
}


@dataclass(frozen=True)
class ResolvedScopeConfig:
    """A scope config with every optional field resolved."""

    scope: EvaluatorScope
    combine: TurnScoreCombine = DEFAULT_TURN_SCORE_COMBINE
    turn_ids: tuple[str, ...] | None = None

    def to_scope_config(self) -> EvaluatorScopeConfig:
        return EvaluatorScopeConfig(
            scope=self.scope,
            combine=self.combine,
            turn_ids=list(self.turn_ids) if self.turn_ids else None,
        )


def get_example_conversations(example_input: MultiTurnExampleInput) -> list[MultiTurnDatasetConversation]:
    """Return the conversations of a multi-turn example in order.

    `input.turns` becomes one conversation with id `default`. Raises `ValueError` when both or
    neither field is set, when a conversation has no turns, when a conversation or turn id
    repeats, or when the example has more than `MAX_EXAMPLE_TURNS` turns.
    """
    turns = example_input.turns
    conversations = example_input.conversations
    if turns and conversations:
        raise ValueError("A multi-turn example sets either input.turns or input.conversations, not both")
    resolved = conversations
    if resolved is None and turns:
        resolved = [MultiTurnDatasetConversation(id=DEFAULT_CONVERSATION_ID, turns=turns)]
    if not resolved:
        raise ValueError("A multi-turn example needs input.turns or input.conversations")

    seen_turn_ids: set[str] = set()
    seen_conversation_ids: set[str] = set()
    for conversation in resolved:
        if conversation.id in seen_conversation_ids:
            raise ValueError(f'Conversation id "{conversation.id}" is used more than once')
        seen_conversation_ids.add(conversation.id)
        if not conversation.turns:
            raise ValueError(f'Conversation "{conversation.id}" has no turns')
        for turn in conversation.turns:
            if turn.id in seen_turn_ids:
                raise ValueError(f'Turn id "{turn.id}" is used more than once')
            seen_turn_ids.add(turn.id)
    if len(seen_turn_ids) > MAX_EXAMPLE_TURNS:
        raise ValueError(
            f"A multi-turn example has {len(seen_turn_ids)} turns, more than the {MAX_EXAMPLE_TURNS} allowed"
        )
    return list(resolved)


def is_transcript(value: Any) -> bool:
    """Whether a task output is a multi-turn transcript, as a `Transcript` or its dict form."""
    if isinstance(value, Transcript):
        return True
    if not isinstance(value, Mapping):
        return False
    conversations = value.get("conversations")
    if not isinstance(conversations, list):
        return False
    if not conversations and not isinstance(value.get("failure"), Mapping):
        return False
    return all(
        isinstance(conversation, Mapping)
        and isinstance(conversation.get("id"), str)
        and isinstance(conversation.get("turns"), list)
        for conversation in conversations
    )


def to_transcript(value: Any) -> Transcript | None:
    """Return the task output as a `Transcript`, or None when it isn't a valid transcript."""
    if isinstance(value, Transcript):
        return value
    if not is_transcript(value):
        return None
    try:
        return Transcript.model_validate(value)
    except ValidationError:
        return None


def get_transcript_turns(transcript: Transcript) -> list[TranscriptTurn]:
    """Every turn of a transcript in the order it ran."""
    return [turn for conversation in transcript.conversations for turn in conversation.turns]


def resolve_scope_config(
    *,
    default_scope: EvaluatorScope | None = None,
    override: EvaluatorScopeConfig | None = None,
) -> ResolvedScopeConfig:
    """Resolve what an evaluator grades: the override, else its default scope, else the final turn."""
    scope: EvaluatorScope = (override.scope if override else None) or default_scope or DEFAULT_EVALUATOR_SCOPE
    combine: TurnScoreCombine = (override.combine if override else None) or DEFAULT_TURN_SCORE_COMBINE
    turn_ids = tuple(sorted(set(override.turn_ids))) if override and override.turn_ids and scope == "turn" else None
    return ResolvedScopeConfig(scope=scope, combine=combine, turn_ids=turn_ids)


def ran_to_completion(transcript: Transcript) -> bool:
    """Whether the example's last turn completed and nothing failed before teardown."""
    failure = transcript.failure
    turns = get_transcript_turns(transcript)
    return (failure is None or failure.phase == "teardown") and bool(turns) and turns[-1].status == "completed"


def select_turns(transcript: Transcript, config: ResolvedScopeConfig) -> list[TranscriptTurn]:
    """Return the turns an evaluator grades.

    `final_turn` and `conversation` select nothing when the example didn't run to completion,
    since there is no final turn or complete conversation to grade. `summed` and `turn` grade
    the turns that ran. Raises `ValueError` when a chosen turn id is not in the transcript.
    """
    turns = get_transcript_turns(transcript)
    if config.scope == "final_turn":
        return turns[-1:] if ran_to_completion(transcript) else []
    if config.scope == "conversation":
        return turns if ran_to_completion(transcript) else []
    if config.scope == "summed" or not config.turn_ids:
        return turns

    wanted = set(config.turn_ids)
    selected = [turn for turn in turns if turn.id in wanted]
    selected_ids = {turn.id for turn in selected}
    missing = [turn_id for turn_id in config.turn_ids if turn_id not in selected_ids]
    if missing:
        raise ValueError(f"Turns not found in the transcript: {', '.join(missing)}")
    return selected


def _find_turn_expected(output: Mapping[str, Any], turn_id: str) -> tuple[bool, Any]:
    turns = output.get("turns")
    if not isinstance(turns, list):
        return False, None
    for entry in turns:
        if isinstance(entry, Mapping) and entry.get("id") == turn_id and "expected" in entry:
            return True, entry["expected"]
    return False, None


def resolve_expected(*, output: Any, scope: EvaluatorScope, turn_id: str | None = None) -> Any:
    """Return the expected answer an evaluator sees.

    - `final_turn`: the turn's entry in `output.turns`, else `output.expected`.
    - `conversation`: `output.expected`.
    - `turn` and `summed`: the turn's own entry.

    Outputs that set neither `expected` nor `turns` are passed as they are to the `final_turn`
    and `conversation` scopes, so single-turn evaluators keep the shape they know. Returns
    None when nothing applies.
    """
    if output is None:
        return None
    if not isinstance(output, Mapping) or ("expected" not in output and "turns" not in output):
        return output if scope in ("final_turn", "conversation") else None

    example_expected = output.get("expected")
    has_turn_entry, turn_expected = _find_turn_expected(output, turn_id) if turn_id is not None else (False, None)

    if scope == "final_turn":
        return turn_expected if has_turn_entry else example_expected
    if scope == "conversation":
        return example_expected
    return turn_expected if has_turn_entry else None


def _hash_turn_ids(turn_ids: Sequence[str]) -> str:
    """djb2 over UTF-8, modulo 2^32, as 8 hex characters."""
    value = 5381
    for byte in "\n".join(turn_ids).encode("utf-8"):
        value = (value * 33 + byte) % 4294967296
    return f"{value:08x}"


def _describe_turns(turn_ids: Sequence[str]) -> str:
    """Name a chosen list of turns: a few plain ids (`turns q1 q3`), else a count and hash."""
    readable = (
        len(turn_ids) <= _MAX_READABLE_TURNS
        and all(_READABLE_TURN_ID.fullmatch(turn_id) for turn_id in turn_ids)
        and len(" ".join(turn_ids)) <= _MAX_READABLE_TURNS_LENGTH
    )
    if readable:
        return f"turns {' '.join(turn_ids)}"
    count = len(turn_ids)
    return f"{count} turn{'' if count == 1 else 's'} {_hash_turn_ids(turn_ids)}"


def derive_score_name(
    *,
    evaluator_name: str,
    config: ResolvedScopeConfig,
    default_scope: EvaluatorScope | None = None,
) -> str:
    """Return the score name for an evaluator graded at a scope.

    An evaluator at its default scope with the average combine rule and every turn keeps its
    name. Anything that changes what the score means is added in parentheses, such as
    `groundedness (per turn)`, `groundedness (per turn, lowest)` or `groundedness (turns q1 q3)`,
    so a changed run is never compared with a baseline under the same name.
    """
    effective_default = default_scope or DEFAULT_EVALUATOR_SCOPE
    parts: list[str] = []
    if config.scope == "turn" and config.turn_ids:
        parts.append(_describe_turns(config.turn_ids))
    elif config.scope != effective_default:
        parts.append(_SCOPE_LABELS[config.scope])
    if config.scope == "turn" and config.combine == "min":
        parts.append("lowest")
    return f"{evaluator_name} ({', '.join(parts)})" if parts else evaluator_name


def compose_scoped_score_name(*, evaluator_name: str, derived_name: str, score_name: str) -> str:
    """Score-document name for one score of a scoped evaluator: `<derived>` or `<derived>.<score>`.

    Raises `ValueError` when the name is longer than the scores stream accepts, so the run fails
    before its scores are rejected at ingest.
    """
    name = derived_name if score_name == evaluator_name else f"{derived_name}.{score_name}"
    if len(name) > MAX_SCORE_NAME_LENGTH:
        raise ValueError(
            f'Score name "{name[:64]}…" is {len(name)} characters, '
            f"over the {MAX_SCORE_NAME_LENGTH} the scores stream accepts"
        )
    return name


def _is_score(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def combine_turn_values(values: Sequence[float | None], method: TurnValueCombine) -> float | None:
    """Combine the values of graded turns into one example score.

    `mean` and `min` skip turns without a score and return None when no turn has one. `sum`
    returns None when any turn is missing its value, because a partial sum would read as a
    cheaper or faster conversation than the one that ran.
    """
    if method == "sum":
        if not values or not all(_is_score(value) for value in values):
            return None
        return float(sum(value for value in values if value is not None))

    scores = [float(value) for value in values if value is not None and _is_score(value)]
    if not scores:
        return None
    if method == "min":
        return min(scores)
    return sum(scores) / len(scores)


__all__ = [
    "DEFAULT_CONVERSATION_ID",
    "DEFAULT_EVALUATOR_SCOPE",
    "DEFAULT_TURN_SCORE_COMBINE",
    "MAX_EXAMPLE_TURNS",
    "MAX_SCORE_NAME_LENGTH",
    "ResolvedScopeConfig",
    "TurnValueCombine",
    "combine_turn_values",
    "compose_scoped_score_name",
    "derive_score_name",
    "get_example_conversations",
    "get_transcript_turns",
    "is_transcript",
    "ran_to_completion",
    "resolve_expected",
    "resolve_scope_config",
    "select_turns",
    "to_transcript",
]
