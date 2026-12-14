# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""How the simulated user picks its next message and answers the agent's prompts."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeAlias

from elastic_evals.multi_turn.models import RunKey, TranscriptTurn
from elastic_evals.multi_turn.targets import AgentPrompt


@dataclass(frozen=True)
class UserTurn:
    """The next user message and its stable turn id."""

    id: str
    message: str


@dataclass(frozen=True)
class UserPolicyContext:
    """What a user policy sees.

    It never includes expected answers or reference replies, so a reactive policy can't steer
    the agent towards the answer.
    """

    run_key: RunKey
    conversation_id: str
    # Turns already sent in this conversation, with what the agent did.
    history: Sequence[TranscriptTurn]
    # Prompts the agent is waiting on after the last turn.
    pending_prompts: Sequence[AgentPrompt]
    # The conversation's scripted messages from the example, without reference replies.
    scripted_turns: Sequence[UserTurn]


NextTurn: TypeAlias = Callable[[UserPolicyContext], "Awaitable[UserTurn | None] | UserTurn | None"]


class UserPolicy(Protocol):
    @property
    def name(self) -> str: ...

    def next_turn(self, context: UserPolicyContext) -> Awaitable[UserTurn | None] | UserTurn | None:
        """Return the next user turn, or None to end the conversation."""
        ...


@dataclass(frozen=True)
class _FunctionPolicy:
    name: str
    _next_turn: NextTurn

    def next_turn(self, context: UserPolicyContext) -> Awaitable[UserTurn | None] | UserTurn | None:
        return self._next_turn(context)


def _next_scripted_turn(context: UserPolicyContext) -> UserTurn | None:
    index = len(context.history)
    return context.scripted_turns[index] if index < len(context.scripted_turns) else None


def scripted() -> UserPolicy:
    """Send the example's scripted messages in order."""
    return _FunctionPolicy("scripted", _next_scripted_turn)


def reactive(next_turn: NextTurn, *, name: str = "reactive") -> UserPolicy:
    """Choose the next message from what the agent did.

    The returned turn ids must be stable across runs, since scores are keyed by them.
    """
    return _FunctionPolicy(name, next_turn)


PromptAnswer: TypeAlias = Callable[[Sequence[AgentPrompt], "str | None"], dict[str, Any]]


def needs_user_message(prompts: Sequence[AgentPrompt]) -> bool:
    """Whether answering the prompts needs a user message, because one of them asks a question."""
    return any(prompt.get("type") == "ask_user_question" for prompt in prompts)


def build_prompt_responses(prompts: Sequence[AgentPrompt], message: str | None) -> dict[str, Any]:
    """Answer the agent's prompts the way a cooperative user would.

    Questions get the user's message as a free-text answer; confirmations and authorizations
    are approved.
    """
    responses: dict[str, Any] = {}
    for prompt in prompts:
        prompt_type = prompt.get("type")
        prompt_id = prompt.get("id")
        if not isinstance(prompt_id, str):
            continue
        if prompt_type == "ask_user_question":
            questions = prompt.get("questions")
            count = len(questions) if isinstance(questions, list) and questions else 1
            answer: dict[str, Any] = {"skipped": True} if message is None else {"custom": message}
            responses[prompt_id] = {"answers": [dict(answer) for _ in range(count)]}
        elif prompt_type == "confirmation":
            responses[prompt_id] = {"allow": True}
        elif prompt_type == "authorization":
            responses[prompt_id] = {"authorized": True}
    return responses


@dataclass(frozen=True)
class PromptPolicy:
    # Approve confirmation and authorization prompts without a scripted message.
    auto_confirm: bool = True
    # Builds the answers; `message` is the next user message when a prompt asks a question.
    answer: PromptAnswer = build_prompt_responses


__all__ = [
    "NextTurn",
    "PromptAnswer",
    "PromptPolicy",
    "UserPolicy",
    "UserPolicyContext",
    "UserTurn",
    "build_prompt_responses",
    "needs_user_message",
    "reactive",
    "scripted",
]
