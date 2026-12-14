# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Systems a multi-turn conversation runs against: Agent Builder agents, model connectors, or anything else."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias

from elastic_evals.api.errors import KibanaAPIError
from elastic_evals.integrations.agent_builder.errors import is_execution_already_exists_error
from elastic_evals.integrations.agent_builder.models import ExecutionMode, ExecutionStream
from elastic_evals.multi_turn.models import RunKey, TranscriptTurnStatus
from elastic_evals.tracing import get_current_trace_id
from elastic_evals.utils.logging import log

if TYPE_CHECKING:
    from elastic_evals.inference.client import ChatCompletionResponse
    from elastic_evals.integrations.agent_builder.client import AgentBuilderClient

logger = log.getChild(__name__)

ConversationMode: TypeAlias = Literal["live", "fixed_history"]
"""How earlier turns are shown to the target.

`live` uses the agent's own replies. `fixed_history` uses each earlier turn's reference reply,
so a per-turn expected answer stays valid when the agent's earlier replies vary.
"""

AgentPrompt: TypeAlias = dict[str, Any]
"""A question the agent asked the user: `id`, `type` (`confirmation`, `authorization`,
`ask_user_question`, ...) and, for questions, `questions`."""


@dataclass(frozen=True)
class ConversationHistoryTurn:
    """An earlier turn of the same conversation."""

    turn_id: str
    message: str
    reply: str | None = None
    # The dataset's reference reply, used in fixed-history mode.
    reference_reply: str | None = None


@dataclass(frozen=True)
class ConversationTurnRequest:
    turn_id: str
    # The user message; also the answer text when the turn answers the agent's prompts.
    message: str
    history: list[ConversationHistoryTurn]
    # When the turn must stop, in event loop time (`asyncio.get_running_loop().time()`).
    deadline: float
    # Answers to the prompts the agent asked in the previous turn, keyed by prompt id.
    prompt_responses: dict[str, Any] | None = None


@dataclass(frozen=True)
class ConversationTurnUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None

    def to_metadata(self) -> dict[str, int]:
        """The usage as stored in transcript metadata, with the key names the Kibana client writes."""
        fields = {
            "inputTokens": self.input_tokens,
            "outputTokens": self.output_tokens,
            "cachedInputTokens": self.cached_input_tokens,
        }
        return {key: value for key, value in fields.items() if value is not None}


@dataclass(frozen=True)
class ConversationTurnResult:
    status: TranscriptTurnStatus
    reply: str | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    # Traces recorded for the turn, in order.
    trace_ids: list[str] = field(default_factory=list)
    # Prompts the agent is waiting on; the next scripted message answers them.
    prompts: list[AgentPrompt] = field(default_factory=list)
    usage: ConversationTurnUsage | None = None
    # Why the turn failed or was aborted.
    error: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class StartConversationParams:
    run_key: RunKey
    # The example's conversation id.
    conversation_id: str


class ConversationSession(Protocol):
    """One conversation with the target."""

    @property
    def target_conversation_id(self) -> str | None:
        """The id the target gave the conversation, such as an Agent Builder conversation id."""
        ...

    async def send_turn(self, request: ConversationTurnRequest) -> ConversationTurnResult: ...


class ConversationTarget(Protocol):
    """The system under evaluation.

    Targets should stop a turn at `request.deadline`; the conversation loop cancels a turn
    that runs well past it.
    """

    @property
    def name(self) -> str: ...

    @property
    def mode(self) -> ConversationMode: ...

    async def start_conversation(self, params: StartConversationParams) -> ConversationSession: ...


def _error_message(error: BaseException) -> str:
    return str(error) or type(error).__name__


def _to_trace_ids(trace_id: Any) -> list[str]:
    values = trace_id if isinstance(trace_id, list) else [trace_id]
    return [value for value in values if isinstance(value, str) and value]


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class _AgentBuilderSession:
    def __init__(self, target: AgentBuilderTarget, conversation_id: str) -> None:
        self._target = target
        self._conversation_id = conversation_id

    @property
    def target_conversation_id(self) -> str | None:
        return self._conversation_id

    async def send_turn(self, request: ConversationTurnRequest) -> ConversationTurnResult:
        target = self._target
        client = target.client
        execution_id = target.create_execution_id()
        stream = ExecutionStream()

        try:
            async with asyncio.timeout_at(request.deadline):
                try:
                    stream = await client.start_turn(
                        agent_id=target.agent_id,
                        execution_id=execution_id,
                        input_text=request.message,
                        conversation_id=self._conversation_id,
                        prompt_responses=request.prompt_responses,
                        connector_id=target.connector_id,
                        execution_mode=target.execution_mode,
                    )
                except Exception as error:
                    # An HTTP error other than "already exists" means the turn didn't start. Anything
                    # else, such as a dropped connection, may have started it, so follow it instead
                    # of sending it again.
                    if (
                        isinstance(error, KibanaAPIError)
                        and error.status_code is not None
                        and not is_execution_already_exists_error(error)
                    ):
                        return self._to_result(None, status="failed", error=_error_message(error))
                    logger.warning(
                        "Starting execution %s failed (%s); following the original turn",
                        execution_id,
                        _error_message(error),
                    )
                stream = await self._follow_until_terminal(execution_id, stream)
        except TimeoutError:
            logger.warning("Turn %s passed its deadline; aborting", execution_id)
            try:
                await client.abort_execution(execution_id)
            except Exception as abort_error:
                logger.warning("Aborting execution %s failed: %s", execution_id, _error_message(abort_error))
            try:
                stored_round = await self._read_round()
            except Exception:
                stored_round = None
            return self._to_result(stored_round, status="aborted", error="The turn passed its deadline")

        self._conversation_id = stream.conversation_id or self._conversation_id
        stored_round = await self._read_round()

        if stream.terminal is None:
            return self._to_result(
                stored_round,
                status="failed",
                error=f"Lost the connection to execution {execution_id} after {target.max_reconnects} reconnects",
            )
        if stream.terminal == "error":
            message = stream.error.message if stream.error else "Agent Builder reported an error"
            return self._to_result(stored_round, status="failed", error=message)
        if stream.terminal == "round_interrupted":
            return self._to_result(stored_round, status="aborted", error="The turn was interrupted")
        return self._to_result(stored_round, status="completed")

    async def _follow_until_terminal(self, execution_id: str, initial: ExecutionStream) -> ExecutionStream:
        target = self._target
        stream = initial
        for attempt in range(1, target.max_reconnects + 1):
            if stream.terminal is not None:
                break
            await asyncio.sleep(target.reconnect_delay_s)
            logger.debug("Following execution %s (attempt %d)", execution_id, attempt)
            try:
                followed = await target.client.follow_execution(execution_id, since=stream.event_count)
            except Exception as error:
                logger.warning("Following execution %s failed: %s", execution_id, _error_message(error))
                continue
            stream = followed.model_copy(update={"conversation_id": followed.conversation_id or stream.conversation_id})
        return stream

    async def _read_round(self) -> dict[str, Any] | None:
        conversation = await self._target.client.get_conversation(self._conversation_id)
        rounds = conversation.get("rounds")
        if not isinstance(rounds, list) or not rounds or not isinstance(rounds[-1], dict):
            return None
        return rounds[-1]

    @staticmethod
    def _to_result(
        stored_round: dict[str, Any] | None,
        *,
        status: TranscriptTurnStatus,
        error: str | None = None,
    ) -> ConversationTurnResult:
        stored = stored_round or {}
        response = stored.get("response")
        reply = response.get("message") if isinstance(response, dict) else None
        steps = stored.get("steps")
        pending_prompts = stored.get("pending_prompts")
        model_usage = stored.get("model_usage")
        return ConversationTurnResult(
            status=status,
            reply=reply if isinstance(reply, str) else None,
            steps=[step for step in steps if isinstance(step, dict)] if isinstance(steps, list) else [],
            trace_ids=_to_trace_ids(stored.get("trace_id")),
            prompts=(
                [prompt for prompt in pending_prompts if isinstance(prompt, dict)]
                if stored.get("status") == "awaiting_prompt" and isinstance(pending_prompts, list)
                else []
            ),
            usage=(
                ConversationTurnUsage(
                    input_tokens=_int_or_none(model_usage.get("input_tokens")),
                    output_tokens=_int_or_none(model_usage.get("output_tokens")),
                    cached_input_tokens=_int_or_none(model_usage.get("cached_input_tokens")),
                )
                if isinstance(model_usage, dict)
                else None
            ),
            error=error,
        )


class AgentBuilderTarget:
    """Runs conversations against an Agent Builder agent, one `converse/async` call per turn.

    Each turn gets its own execution id and is never sent twice. A dropped connection is
    followed through the executions API, a repeated request that Agent Builder rejects as
    already existing follows the original turn, and a turn that passes its deadline is
    aborted. The reply, steps, usage and trace ids are read from the stored round.
    """

    mode: ConversationMode = "live"

    def __init__(
        self,
        client: AgentBuilderClient,
        agent_id: str,
        *,
        connector_id: str | None = None,
        execution_mode: ExecutionMode | None = None,
        max_reconnects: int = 5,
        reconnect_delay_s: float = 1.0,
        create_execution_id: Callable[[], str] | None = None,
    ) -> None:
        self.client = client
        self.agent_id = agent_id
        self.connector_id = connector_id
        # Where turns run. When None, Agent Builder decides; long turns run in the background.
        self.execution_mode = execution_mode
        self.max_reconnects = max_reconnects
        self.reconnect_delay_s = reconnect_delay_s
        self.create_execution_id = create_execution_id or (lambda: str(uuid.uuid4()))
        self.name = f"agent-builder:{agent_id}"

    async def start_conversation(self, params: StartConversationParams) -> ConversationSession:
        run_key = params.run_key
        conversation_id = await self.client.create_conversation(
            agent_id=self.agent_id,
            title=f"eval {run_key.example_id} / {params.conversation_id} / rep {run_key.repetition}",
        )
        return _AgentBuilderSession(self, conversation_id)


def _history_reply(turn: ConversationHistoryTurn, mode: ConversationMode) -> str:
    if mode == "live":
        return turn.reply or ""
    if turn.reference_reply is None:
        raise ValueError(f'Fixed-history mode needs a reference_reply for turn "{turn.turn_id}"')
    return turn.reference_reply


def _usage_from_inference(usage: Mapping[str, Any] | None) -> ConversationTurnUsage | None:
    if not usage:
        return None
    prompt_details = usage.get("prompt_tokens_details")
    cached = prompt_details.get("cached_tokens") if isinstance(prompt_details, Mapping) else None
    return ConversationTurnUsage(
        input_tokens=_int_or_none(usage.get("prompt_tokens", usage.get("input_tokens"))),
        output_tokens=_int_or_none(usage.get("completion_tokens", usage.get("output_tokens"))),
        cached_input_tokens=_int_or_none(cached if cached is not None else usage.get("cached_input_tokens")),
    )


class ChatCompletionClient(Protocol):
    """What `ModelConnectorTarget` needs from an inference client, such as `KibanaInferenceClient`."""

    async def chat_completion(self, messages: list[dict[str, Any]]) -> ChatCompletionResponse: ...


class _StatelessSession:
    target_conversation_id: str | None = None

    def __init__(self, send: Callable[[ConversationTurnRequest], Awaitable[ConversationTurnResult]]) -> None:
        self._send = send

    async def send_turn(self, request: ConversationTurnRequest) -> ConversationTurnResult:
        return await self._send(request)


class ModelConnectorTarget:
    """Runs conversations against a model connector through the Kibana inference client.

    The framework owns the message history, so both `live` and `fixed_history` modes are available.
    """

    name = "model-connector"

    def __init__(
        self,
        inference_client: ChatCompletionClient,
        *,
        mode: ConversationMode = "live",
        system: str | None = None,
    ) -> None:
        self.inference_client = inference_client
        self.mode: ConversationMode = mode
        self.system = system

    async def start_conversation(self, params: StartConversationParams) -> ConversationSession:
        return _StatelessSession(self._send_turn)

    async def _send_turn(self, request: ConversationTurnRequest) -> ConversationTurnResult:
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system}] if self.system else []
        for turn in request.history:
            messages.append({"role": "user", "content": turn.message})
            messages.append({"role": "assistant", "content": _history_reply(turn, self.mode)})
        messages.append({"role": "user", "content": request.message})

        async with asyncio.timeout_at(request.deadline):
            response = await self.inference_client.chat_completion(messages)
        trace_id = get_current_trace_id()
        return ConversationTurnResult(
            status="completed",
            reply=response.message.content or "",
            trace_ids=[trace_id] if trace_id else [],
            usage=_usage_from_inference(response.usage),
        )


CustomSendTurn: TypeAlias = Callable[
    [ConversationTurnRequest, StartConversationParams, "str | None"],
    Awaitable["ConversationTurnResult | Mapping[str, Any]"],
]
CustomStart: TypeAlias = Callable[[StartConversationParams], Awaitable["str | None"]]

_RESULT_FIELDS = frozenset(
    {"status", "reply", "steps", "trace_ids", "prompts", "usage", "error", "metadata"},
)


class CustomTarget:
    """Wraps an external agent, or any system the built-in targets don't cover, as a target.

    `send_turn(request, params, target_conversation_id)` returns a `ConversationTurnResult` or
    a mapping of its fields (at least `reply`); missing fields default to a completed turn. In
    `fixed_history` mode it must answer against the reference replies in `request.history`.
    `start(params)`, called once per conversation, may return the id recorded in the transcript.
    """

    def __init__(
        self,
        name: str,
        send_turn: CustomSendTurn,
        *,
        mode: ConversationMode = "live",
        start: CustomStart | None = None,
    ) -> None:
        self.name = name
        self.mode: ConversationMode = mode
        self._send_turn = send_turn
        self._start = start

    async def start_conversation(self, params: StartConversationParams) -> ConversationSession:
        target_conversation_id = await self._start(params) if self._start else None

        async def send(request: ConversationTurnRequest) -> ConversationTurnResult:
            async with asyncio.timeout_at(request.deadline):
                result = await self._send_turn(request, params, target_conversation_id)
            if isinstance(result, ConversationTurnResult):
                return result
            unknown = set(result) - _RESULT_FIELDS
            if unknown:
                raise ValueError(f"Unknown turn result fields: {', '.join(sorted(unknown))}")
            return replace(ConversationTurnResult(status="completed"), **dict(result))

        session = _StatelessSession(send)
        session.target_conversation_id = target_conversation_id
        return session


__all__ = [
    "AgentBuilderTarget",
    "AgentPrompt",
    "ChatCompletionClient",
    "ConversationHistoryTurn",
    "ConversationMode",
    "ConversationSession",
    "ConversationTarget",
    "ConversationTurnRequest",
    "ConversationTurnResult",
    "ConversationTurnUsage",
    "CustomTarget",
    "ModelConnectorTarget",
    "StartConversationParams",
]
