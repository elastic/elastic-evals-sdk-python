# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""The conversation loop: runs the conversations of a multi-turn example and returns its transcript."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias

from elastic_evals.multi_turn.models import (
    MAX_FAILURE_MESSAGE_LENGTH,
    MAX_TURN_MESSAGE_LENGTH,
    MAX_TURN_REPLY_LENGTH,
    MAX_TURN_STEPS,
    MAX_TURN_TRACE_IDS,
    MultiTurnExampleInput,
    MultiTurnSeedingData,
    MultiTurnSeedingTurn,
    RunKey,
    Transcript,
    TranscriptConversation,
    TranscriptFailure,
    TranscriptFailurePhase,
    TranscriptTurn,
)
from elastic_evals.multi_turn.policies import (
    PromptPolicy,
    UserPolicy,
    UserPolicyContext,
    UserTurn,
    needs_user_message,
    scripted,
)
from elastic_evals.multi_turn.rules import get_example_conversations
from elastic_evals.multi_turn.targets import (
    AgentPrompt,
    ConversationHistoryTurn,
    ConversationSession,
    ConversationTarget,
    ConversationTurnRequest,
    ConversationTurnResult,
    ConversationTurnUsage,
    StartConversationParams,
)
from elastic_evals.tracing import with_turn_span
from elastic_evals.utils.logging import log

if TYPE_CHECKING:
    from elastic_evals.types import ExampleWithId, ExperimentTaskContext

DEFAULT_MAX_TURNS = 50
DEFAULT_MAX_PROMPT_CONTINUATIONS = 3
DEFAULT_TURN_TIMEOUT_S = 10 * 60.0
DEFAULT_EXAMPLE_TIMEOUT_S = 60 * 60.0
# Targets stop a turn at its deadline themselves; the loop cancels one that overruns it by this much.
DEADLINE_GRACE_S = 30.0


@dataclass(frozen=True)
class HookContext:
    """What a hook receives. Fields that don't apply to a hook are None."""

    run_key: RunKey
    example: ExampleWithId
    # before_example: the example's `seeding_data`.
    seeding_data: MultiTurnSeedingData | None = None
    conversation_id: str | None = None
    turn_id: str | None = None
    # before_turn: the turn's entry in `seeding_data.turns`, when it has one.
    seeding: MultiTurnSeedingTurn | None = None
    # after_example: the transcript so far.
    transcript: Transcript | None = None


Hook: TypeAlias = Callable[[HookContext], "Awaitable[Any] | Any"]


@dataclass(frozen=True)
class ConversationHooks:
    # Before the first conversation, for example to load `seeding_data.history_ref`.
    before_example: Hook | None = None
    before_conversation: Hook | None = None
    # Before each turn, with the turn's entry in `seeding_data.turns` when it has one.
    before_turn: Hook | None = None
    # After the example, whether or not it failed. Always runs.
    after_example: Hook | None = None


class ConversationTask(Protocol):
    """An experiment task that runs a multi-turn example and returns its transcript."""

    async def __call__(self, example: ExampleWithId, context: ExperimentTaskContext | None = None) -> Transcript: ...


class _ConversationFailure(Exception):
    def __init__(
        self,
        phase: TranscriptFailurePhase,
        message: str,
        *,
        conversation_id: str | None = None,
        turn_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.phase: TranscriptFailurePhase = phase
        self.message = message
        self.conversation_id = conversation_id
        self.turn_id = turn_id


def _error_message(error: BaseException) -> str:
    return str(error) or type(error).__name__


async def _resolve(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


async def _run_phase(
    phase: TranscriptFailurePhase,
    fn: Callable[[], Any],
    *,
    conversation_id: str | None = None,
    turn_id: str | None = None,
) -> Any:
    try:
        return await _resolve(fn())
    except _ConversationFailure:
        raise
    except Exception as error:
        raise _ConversationFailure(
            phase, _error_message(error), conversation_id=conversation_id, turn_id=turn_id
        ) from error


def _add_usage(
    total: ConversationTurnUsage | None, usage: ConversationTurnUsage | None
) -> ConversationTurnUsage | None:
    if usage is None:
        return total
    if total is None:
        return usage

    def add(first: int | None, second: int | None) -> int | None:
        return None if first is None and second is None else (first or 0) + (second or 0)

    return ConversationTurnUsage(
        input_tokens=add(total.input_tokens, usage.input_tokens),
        output_tokens=add(total.output_tokens, usage.output_tokens),
        cached_input_tokens=add(total.cached_input_tokens, usage.cached_input_tokens),
    )


def _build_turn(
    *,
    turn: UserTurn,
    index: int,
    conversation_id: str,
    result: ConversationTurnResult,
    steps: list[dict[str, Any]],
    trace_ids: list[str],
    usage: ConversationTurnUsage | None,
    started_at: datetime,
    duration_ms: float,
) -> TranscriptTurn:
    metadata: dict[str, Any] = dict(result.metadata or {})
    if usage is not None:
        metadata["usage"] = usage.to_metadata()
    if result.prompts:
        metadata["pending_prompts"] = result.prompts
    if result.error:
        metadata["error"] = result.error

    unique_trace_ids = list(dict.fromkeys(trace_ids))
    reply = result.reply
    truncated = (
        len(turn.message) > MAX_TURN_MESSAGE_LENGTH
        or (reply is not None and len(reply) > MAX_TURN_REPLY_LENGTH)
        or len(steps) > MAX_TURN_STEPS
        or len(unique_trace_ids) > MAX_TURN_TRACE_IDS
    )
    return TranscriptTurn(
        id=turn.id,
        index=index,
        conversation_id=conversation_id,
        message=turn.message[:MAX_TURN_MESSAGE_LENGTH],
        reply=reply[:MAX_TURN_REPLY_LENGTH] if reply is not None else None,
        steps=steps[:MAX_TURN_STEPS],
        trace_ids=unique_trace_ids[:MAX_TURN_TRACE_IDS],
        status=result.status,
        started_at=started_at.isoformat().replace("+00:00", "Z"),
        duration_ms=duration_ms,
        metadata=metadata or None,
        truncated=True if truncated else None,
    )


def create_conversation_task(
    target: ConversationTarget,
    user_policy: UserPolicy | None = None,
    hooks: ConversationHooks | None = None,
    prompts: PromptPolicy | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_prompt_continuations: int = DEFAULT_MAX_PROMPT_CONTINUATIONS,
    turn_timeout_s: float = DEFAULT_TURN_TIMEOUT_S,
    example_timeout_s: float = DEFAULT_EXAMPLE_TIMEOUT_S,
    logger: logging.Logger | None = None,
) -> ConversationTask:
    """Create a task that runs the conversations of a multi-turn example against a target.

    Turns are sent in order with the conversation's context. Prompts the agent asks are
    answered: confirmations automatically, questions with the next user message, which keeps
    its turn id. Hooks run before the example, each conversation and each turn, and after the
    example. Failures are recorded in the transcript with the turns that completed, so the
    task never raises and evaluators still run.
    """
    policy = user_policy or scripted()
    conversation_hooks = hooks or ConversationHooks()
    prompt_policy = prompts or PromptPolicy()
    task_logger = logger or log

    async def run_turn(
        *,
        session: ConversationSession,
        turn: UserTurn,
        index: int,
        conversation_id: str,
        pending_prompts: list[AgentPrompt],
        history: list[TranscriptTurn],
        reference_replies: dict[str, str | None],
        example_deadline: float,
    ) -> tuple[TranscriptTurn, list[AgentPrompt]]:
        loop = asyncio.get_running_loop()
        started = loop.time()
        started_at = datetime.now(timezone.utc)
        deadline = min(started + turn_timeout_s, example_deadline)
        history_turns = [
            ConversationHistoryTurn(
                turn_id=previous.id,
                message=previous.message,
                reply=previous.reply,
                reference_reply=reference_replies.get(previous.id),
            )
            for previous in history
        ]

        async def send(prompt_responses: dict[str, Any] | None) -> ConversationTurnResult:
            request = ConversationTurnRequest(
                turn_id=turn.id,
                message=turn.message,
                history=history_turns,
                deadline=deadline,
                prompt_responses=prompt_responses,
            )
            try:
                async with asyncio.timeout_at(deadline + DEADLINE_GRACE_S):
                    return await session.send_turn(request)
            except Exception as error:
                return ConversationTurnResult(
                    status="aborted" if loop.time() >= deadline else "failed",
                    error=_error_message(error),
                )

        async def run() -> tuple[TranscriptTurn, list[AgentPrompt]]:
            result = await send(prompt_policy.answer(pending_prompts, turn.message) if pending_prompts else None)
            steps = list(result.steps)
            trace_ids = list(result.trace_ids)
            usage = result.usage

            continuation = 0
            while (
                prompt_policy.auto_confirm
                and result.status == "completed"
                and result.prompts
                and not needs_user_message(result.prompts)
                and continuation < max_prompt_continuations
            ):
                task_logger.debug("Approving %d prompt(s) in turn %s", len(result.prompts), turn.id)
                result = await send(prompt_policy.answer(result.prompts, None))
                steps.extend(result.steps)
                trace_ids.extend(result.trace_ids)
                usage = _add_usage(usage, result.usage)
                continuation += 1

            transcript_turn = _build_turn(
                turn=turn,
                index=index,
                conversation_id=conversation_id,
                result=result,
                steps=steps,
                trace_ids=trace_ids,
                usage=usage,
                started_at=started_at,
                duration_ms=max(0.0, (loop.time() - started) * 1000),
            )
            return transcript_turn, list(result.prompts)

        outcome, _ = await with_turn_span(
            f"turn {turn.id}",
            {"evals.conversation.id": conversation_id, "evals.turn.id": turn.id, "evals.turn.index": index},
            run,
        )
        transcript_turn, next_prompts = outcome
        return transcript_turn, next_prompts

    async def run_conversations(
        example: ExampleWithId,
        run_key: RunKey,
        conversations: list[TranscriptConversation],
    ) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + example_timeout_s
        turn_count = 0
        used_turn_ids: set[str] = set()

        example_input = await _run_phase("setup", lambda: MultiTurnExampleInput.model_validate(example.input or {}))
        example_conversations = await _run_phase("setup", lambda: get_example_conversations(example_input))
        seeding_data: MultiTurnSeedingData | None = example_input.seeding_data
        if conversation_hooks.before_example:
            before_example = conversation_hooks.before_example
            await _run_phase(
                "setup",
                lambda: before_example(HookContext(run_key=run_key, example=example, seeding_data=seeding_data)),
            )

        for example_conversation in example_conversations:
            conversation_id = example_conversation.id
            transcript_conversation = TranscriptConversation(id=conversation_id, turns=[])
            conversations.append(transcript_conversation)

            if conversation_hooks.before_conversation:
                before_conversation = conversation_hooks.before_conversation
                await _run_phase(
                    "setup",
                    lambda: before_conversation(
                        HookContext(run_key=run_key, example=example, conversation_id=conversation_id)
                    ),
                    conversation_id=conversation_id,
                )
            session: ConversationSession = await _run_phase(
                "agent_call",
                lambda: target.start_conversation(
                    StartConversationParams(run_key=run_key, conversation_id=conversation_id)
                ),
                conversation_id=conversation_id,
            )
            if session.target_conversation_id:
                transcript_conversation.target_conversation_id = session.target_conversation_id
            scripted_turns = [UserTurn(id=turn.id, message=turn.message) for turn in example_conversation.turns]
            reference_replies = {turn.id: turn.reference_reply for turn in example_conversation.turns}
            pending_prompts: list[AgentPrompt] = []

            while turn_count < max_turns:
                if loop.time() >= deadline:
                    raise _ConversationFailure(
                        "agent_call", "The example passed its deadline", conversation_id=conversation_id
                    )
                policy_context = UserPolicyContext(
                    run_key=run_key,
                    conversation_id=conversation_id,
                    history=tuple(transcript_conversation.turns),
                    pending_prompts=tuple(pending_prompts),
                    scripted_turns=tuple(scripted_turns),
                )

                async def choose_next_turn(context: UserPolicyContext = policy_context) -> UserTurn | None:
                    next_turn: UserTurn | None = await _resolve(policy.next_turn(context))
                    if next_turn is not None and (not next_turn.id or next_turn.id in used_turn_ids):
                        raise ValueError(f'The user policy returned a missing or repeated turn id "{next_turn.id}"')
                    return next_turn

                next_turn: UserTurn | None = await _run_phase(
                    "next_message", choose_next_turn, conversation_id=conversation_id
                )
                if next_turn is None:
                    break
                used_turn_ids.add(next_turn.id)

                if conversation_hooks.before_turn:
                    before_turn = conversation_hooks.before_turn
                    turn_seeding = (
                        next(
                            (entry for entry in (seeding_data.turns or []) if entry.id == next_turn.id),
                            None,
                        )
                        if seeding_data
                        else None
                    )
                    turn_hook_context = HookContext(
                        run_key=run_key,
                        example=example,
                        conversation_id=conversation_id,
                        turn_id=next_turn.id,
                        seeding=turn_seeding,
                    )
                    await _run_phase(
                        "setup",
                        lambda: before_turn(turn_hook_context),
                        conversation_id=conversation_id,
                        turn_id=next_turn.id,
                    )

                transcript_turn, pending_prompts = await run_turn(
                    session=session,
                    turn=next_turn,
                    index=turn_count,
                    conversation_id=conversation_id,
                    pending_prompts=pending_prompts,
                    history=transcript_conversation.turns,
                    reference_replies=reference_replies,
                    example_deadline=deadline,
                )
                transcript_conversation.turns.append(transcript_turn)
                if session.target_conversation_id:
                    transcript_conversation.target_conversation_id = session.target_conversation_id
                turn_count += 1

                if transcript_turn.status != "completed":
                    error = (transcript_turn.metadata or {}).get("error")
                    raise _ConversationFailure(
                        "agent_call",
                        str(error) if error else f"The turn {transcript_turn.status}",
                        conversation_id=conversation_id,
                        turn_id=next_turn.id,
                    )

    async def task(example: ExampleWithId, context: ExperimentTaskContext | None = None) -> Transcript:
        run_key = (
            context.run_key
            if context is not None
            else RunKey(
                execution_id="unknown",
                model=target.name,
                example_id=getattr(example, "id", None) or "unknown",
                repetition=0,
            )
        )
        conversations: list[TranscriptConversation] = []
        failure: TranscriptFailure | None = None

        try:
            await run_conversations(example, run_key, conversations)
        except Exception as error:
            conversation_failure = (
                error
                if isinstance(error, _ConversationFailure)
                else _ConversationFailure("agent_call", _error_message(error))
            )
            failure = TranscriptFailure(
                phase=conversation_failure.phase,
                message=conversation_failure.message[:MAX_FAILURE_MESSAGE_LENGTH],
                conversation_id=conversation_failure.conversation_id,
                turn_id=conversation_failure.turn_id,
            )
            task_logger.warning("Example %s failed during %s: %s", run_key.example_id, failure.phase, failure.message)
        finally:
            if conversation_hooks.after_example:
                try:
                    snapshot = Transcript(conversations=list(conversations), failure=failure)
                    await _resolve(
                        conversation_hooks.after_example(
                            HookContext(run_key=run_key, example=example, transcript=snapshot)
                        )
                    )
                except Exception as error:
                    message = _error_message(error)
                    task_logger.warning("after_example failed for %s: %s", run_key.example_id, message)
                    if failure is None:
                        failure = TranscriptFailure(phase="teardown", message=message[:MAX_FAILURE_MESSAGE_LENGTH])

        return Transcript(conversations=conversations, failure=failure)

    return task


__all__ = [
    "ConversationHooks",
    "ConversationTask",
    "DEADLINE_GRACE_S",
    "HookContext",
    "create_conversation_task",
]
