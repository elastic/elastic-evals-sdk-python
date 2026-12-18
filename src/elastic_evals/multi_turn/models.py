# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Multi-turn dataset, transcript and scope models, mirroring the Kibana evals contracts."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

MultiTurnId: TypeAlias = Annotated[str, Field(min_length=1, max_length=256)]
"""Stable id of a conversation or turn. Turn ids are unique across every conversation of an example."""

TranscriptTurnStatus: TypeAlias = Literal["completed", "failed", "aborted"]
TranscriptFailurePhase: TypeAlias = Literal["setup", "agent_call", "next_message", "teardown"]
EvaluatorScope: TypeAlias = Literal["final_turn", "summed", "conversation", "turn"]
TurnScoreCombine: TypeAlias = Literal["mean", "min"]

MAX_TURN_MESSAGE_LENGTH = 65536
MAX_TURN_REPLY_LENGTH = 262144
MAX_TURN_STEPS = 500
MAX_TURN_TRACE_IDS = 50
MAX_FAILURE_MESSAGE_LENGTH = 4096


class MultiTurnDatasetTurn(BaseModel):
    id: MultiTurnId
    message: Annotated[str, Field(min_length=1, max_length=MAX_TURN_MESSAGE_LENGTH)]
    # Shown as the agent's reply in fixed-history mode; ignored in live mode.
    reference_reply: Annotated[str, Field(max_length=MAX_TURN_MESSAGE_LENGTH)] | None = None


class MultiTurnDatasetConversation(BaseModel):
    id: MultiTurnId
    turns: Annotated[list[MultiTurnDatasetTurn], Field(min_length=1, max_length=200)]


class MultiTurnSeedingTurn(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: MultiTurnId
    history_ref: Annotated[str, Field(max_length=2048)] | None = None


class MultiTurnSeedingData(BaseModel):
    """State to load before the example (`history_ref`) and before turns (`turns`); hooks interpret it."""

    model_config = ConfigDict(extra="allow")

    history_ref: Annotated[str, Field(max_length=2048)] | None = None
    turns: Annotated[list[MultiTurnSeedingTurn], Field(max_length=200)] | None = None


class MultiTurnExampleInput(BaseModel):
    """Set either `turns` (one conversation) or `conversations` (several), not both."""

    model_config = ConfigDict(extra="allow")

    turns: Annotated[list[MultiTurnDatasetTurn], Field(min_length=1, max_length=200)] | None = None
    conversations: Annotated[list[MultiTurnDatasetConversation], Field(min_length=1, max_length=50)] | None = None
    seeding_data: MultiTurnSeedingData | None = None


class MultiTurnExpectedTurn(BaseModel):
    id: MultiTurnId
    expected: Any


class MultiTurnExampleOutput(BaseModel):
    """Final-turn evaluators read the final turn's `turns` entry, then `expected`; conversation
    evaluators read `expected`; per-turn evaluators read each turn's entry."""

    model_config = ConfigDict(extra="allow")

    expected: Any = None
    rubrics: Annotated[list[Annotated[str, Field(min_length=1, max_length=2048)]], Field(max_length=50)] | None = None
    turns: Annotated[list[MultiTurnExpectedTurn], Field(max_length=200)] | None = None


class TranscriptTurn(BaseModel):
    id: MultiTurnId
    index: Annotated[int, Field(ge=0)]
    conversation_id: MultiTurnId
    message: Annotated[str, Field(max_length=MAX_TURN_MESSAGE_LENGTH)]
    reply: Annotated[str, Field(max_length=MAX_TURN_REPLY_LENGTH)] | None = None
    steps: Annotated[list[dict[str, Any]], Field(max_length=MAX_TURN_STEPS)] | None = None
    trace_ids: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=256)]], Field(max_length=MAX_TURN_TRACE_IDS)
    ]
    status: TranscriptTurnStatus
    started_at: Annotated[str, Field(max_length=64)] | None = None
    duration_ms: Annotated[float, Field(ge=0)] | None = None
    metadata: dict[str, Any] | None = None
    truncated: bool | None = None


class TranscriptConversation(BaseModel):
    id: MultiTurnId
    # The id the target gave the conversation, such as an Agent Builder conversation id.
    target_conversation_id: Annotated[str, Field(max_length=256)] | None = None
    turns: Annotated[list[TranscriptTurn], Field(max_length=200)]


class TranscriptFailure(BaseModel):
    phase: TranscriptFailurePhase
    message: Annotated[str, Field(max_length=MAX_FAILURE_MESSAGE_LENGTH)]
    conversation_id: MultiTurnId | None = None
    turn_id: MultiTurnId | None = None


class Transcript(BaseModel):
    """Every conversation and turn of a multi-turn run in order, plus any failure.

    Turns completed before a failure are kept.
    """

    conversations: Annotated[list[TranscriptConversation], Field(max_length=50)]
    failure: TranscriptFailure | None = None
    truncated: bool | None = None


class RunKey(BaseModel):
    """Identifies one run of an example; suites map it to their own index or memory scope."""

    execution_id: Annotated[str, Field(max_length=1024)]
    model: Annotated[str, Field(max_length=256)]
    example_id: Annotated[str, Field(max_length=1024)]
    repetition: Annotated[int, Field(ge=0)]


class EvaluatorScopeConfig(BaseModel):
    scope: EvaluatorScope
    combine: TurnScoreCombine | None = None
    # Grade only these turns. Applies to the `turn` scope.
    turn_ids: Annotated[list[MultiTurnId], Field(min_length=1, max_length=200)] | None = None


__all__ = [
    "EvaluatorScope",
    "EvaluatorScopeConfig",
    "MultiTurnDatasetConversation",
    "MultiTurnDatasetTurn",
    "MultiTurnExampleInput",
    "MultiTurnExampleOutput",
    "MultiTurnExpectedTurn",
    "MultiTurnId",
    "MultiTurnSeedingData",
    "MultiTurnSeedingTurn",
    "RunKey",
    "Transcript",
    "TranscriptConversation",
    "TranscriptFailure",
    "TranscriptFailurePhase",
    "TranscriptTurn",
    "TranscriptTurnStatus",
    "TurnScoreCombine",
]
