# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

from elastic_evals.inference.client import ChatCompletionResponse, ChatMessage
from elastic_evals.multi_turn import (
    ConversationHooks,
    ConversationMode,
    ConversationTurnRequest,
    ConversationTurnResult,
    ConversationTurnUsage,
    CustomTarget,
    HookContext,
    ModelConnectorTarget,
    PromptPolicy,
    RunKey,
    StartConversationParams,
    UserPolicyContext,
    UserTurn,
    create_conversation_task,
    reactive,
)
from elastic_evals.tracing import get_current_trace_id
from elastic_evals.types import ExampleWithId, ExperimentTaskContext

FIXTURES = Path(__file__).parent.parent / "fixtures" / "multi_turn"
EXAMPLES = json.loads((FIXTURES / "examples.json").read_text())["examples"]
RUN_KEY = RunKey(execution_id="run-1", model="model-a", example_id="ex-1", repetition=2)
CONTEXT = ExperimentTaskContext(example_index=0, repetition=2, run_key=RUN_KEY)

Responder = Callable[[ConversationTurnRequest], ConversationTurnResult]


def _example(name: str) -> ExampleWithId:
    fixture = EXAMPLES[name]
    return ExampleWithId(id="ex-1", input=fixture["input"], output=fixture["output"])


def _reply(text: str, **fields: Any) -> ConversationTurnResult:
    return ConversationTurnResult(status="completed", reply=text, **fields)


class FakeTarget:
    """Records every conversation and turn, and answers with `respond`."""

    mode: ConversationMode = "live"
    name = "fake"

    def __init__(self, respond: Responder | None = None, *, fail_start: bool = False) -> None:
        self.respond = respond or (lambda request: _reply(f"reply to {request.turn_id}"))
        self.fail_start = fail_start
        self.started: list[StartConversationParams] = []
        self.requests: list[ConversationTurnRequest] = []
        self.trace_ids: list[str | None] = []

    async def start_conversation(self, params: StartConversationParams) -> Any:
        if self.fail_start:
            raise RuntimeError("cannot start")
        self.started.append(params)
        target = self

        class Session:
            target_conversation_id = f"target-{params.conversation_id}"

            async def send_turn(self, request: ConversationTurnRequest) -> ConversationTurnResult:
                target.requests.append(request)
                target.trace_ids.append(get_current_trace_id())
                return target.respond(request)

        return Session()


@pytest.fixture
def tracer_provider(reset_tracer_provider: None) -> Iterator[None]:
    trace.set_tracer_provider(TracerProvider())
    yield


@pytest.mark.asyncio
async def test_sessions_then_question_runs_every_conversation_with_hooks(tracer_provider: None) -> None:
    calls: list[tuple[str, HookContext]] = []

    def record(name: str) -> Callable[[HookContext], None]:
        return lambda context: calls.append((name, context))

    async def after_example(context: HookContext) -> None:
        calls.append(("after_example", context))

    target = FakeTarget()
    task = create_conversation_task(
        target,
        hooks=ConversationHooks(
            before_example=record("before_example"),
            before_conversation=record("before_conversation"),
            before_turn=record("before_turn"),
            after_example=after_example,
        ),
    )

    transcript = await task(_example("sessions_then_question"), CONTEXT)

    assert transcript.failure is None
    assert [conversation.id for conversation in transcript.conversations] == ["session-1", "question"]
    assert [conversation.target_conversation_id for conversation in transcript.conversations] == [
        "target-session-1",
        "target-question",
    ]
    turns = [turn for conversation in transcript.conversations for turn in conversation.turns]
    assert [(turn.id, turn.index, turn.conversation_id, turn.reply) for turn in turns] == [
        ("s1-t1", 0, "session-1", "reply to s1-t1"),
        ("q1", 1, "question", "reply to q1"),
    ]
    assert [request.history for request in target.requests] == [[], []]

    assert [name for name, _ in calls] == [
        "before_example",
        "before_conversation",
        "before_turn",
        "before_conversation",
        "before_turn",
        "after_example",
    ]
    assert all(context.run_key == RUN_KEY for _, context in calls)
    assert calls[0][1].seeding_data is not None
    assert calls[0][1].seeding_data.history_ref == "checkout/initial-history.json"
    assert calls[2][1].turn_id == "s1-t1" and calls[2][1].seeding is None
    assert calls[4][1].turn_id == "q1"
    assert calls[4][1].seeding is not None and calls[4][1].seeding.history_ref == "checkout/ownership-change.json"
    after_transcript = calls[-1][1].transcript
    assert after_transcript is not None and len(after_transcript.conversations) == 2
    assert [params.run_key for params in target.started] == [RUN_KEY, RUN_KEY]

    # Each turn runs in its own root span, so turns get different trace ids.
    assert target.trace_ids[0] and target.trace_ids[1] and target.trace_ids[0] != target.trace_ids[1]


@pytest.mark.asyncio
async def test_history_and_turn_metadata_are_recorded() -> None:
    def respond(request: ConversationTurnRequest) -> ConversationTurnResult:
        return _reply(
            f"reply to {request.turn_id}",
            steps=[{"type": "tool_call", "tool_id": "search"}],
            trace_ids=[f"trace-{request.turn_id}", f"trace-{request.turn_id}"],
            usage=ConversationTurnUsage(input_tokens=10, output_tokens=2),
        )

    target = FakeTarget(respond)
    transcript = await create_conversation_task(target)(_example("single_conversation"), CONTEXT)

    assert [turn.turn_id for turn in target.requests[2].history] == ["t1", "t2"]
    assert target.requests[2].history[1].reply == "reply to t2"
    assert target.requests[2].history[1].reference_reply == "Elastic."
    turn = transcript.conversations[0].turns[0]
    assert turn.trace_ids == ["trace-t1"]
    assert turn.steps == [{"type": "tool_call", "tool_id": "search"}]
    assert turn.metadata == {"usage": {"inputTokens": 10, "outputTokens": 2}}
    assert turn.started_at is not None and turn.duration_ms is not None


@pytest.mark.asyncio
async def test_without_context_the_run_key_is_derived() -> None:
    target = FakeTarget()
    await create_conversation_task(target)(_example("legacy_output"))
    assert target.started[0].run_key == RunKey(execution_id="unknown", model="fake", example_id="ex-1", repetition=0)


@pytest.mark.asyncio
async def test_setup_failure_is_recorded_and_after_example_still_runs() -> None:
    after: list[HookContext] = []

    def fail(context: HookContext) -> None:
        raise RuntimeError("could not load history")

    target = FakeTarget()
    task = create_conversation_task(target, hooks=ConversationHooks(before_example=fail, after_example=after.append))
    transcript = await task(_example("single_conversation"), CONTEXT)

    assert transcript.failure is not None
    assert transcript.failure.model_dump(exclude_none=True) == {"phase": "setup", "message": "could not load history"}
    assert transcript.conversations == []
    assert target.requests == []
    assert len(after) == 1


@pytest.mark.asyncio
async def test_invalid_example_input_is_a_setup_failure() -> None:
    transcript = await create_conversation_task(FakeTarget())(
        ExampleWithId(id="ex-1", input={"question": "hi"}), CONTEXT
    )
    assert transcript.failure is not None and transcript.failure.phase == "setup"
    assert "needs input.turns or input.conversations" in transcript.failure.message


@pytest.mark.asyncio
async def test_before_turn_failure_is_a_setup_failure_at_that_turn() -> None:
    def fail(context: HookContext) -> None:
        if context.turn_id == "t2":
            raise RuntimeError("seed failed")

    transcript = await create_conversation_task(FakeTarget(), hooks=ConversationHooks(before_turn=fail))(
        _example("single_conversation"), CONTEXT
    )
    assert transcript.failure is not None
    assert (transcript.failure.phase, transcript.failure.conversation_id, transcript.failure.turn_id) == (
        "setup",
        "default",
        "t2",
    )
    assert [turn.id for turn in transcript.conversations[0].turns] == ["t1"]


@pytest.mark.asyncio
async def test_agent_call_failure_keeps_completed_turns() -> None:
    def respond(request: ConversationTurnRequest) -> ConversationTurnResult:
        if request.turn_id == "t2":
            raise RuntimeError("Request failed with status 502")
        return _reply("ok")

    transcript = await create_conversation_task(FakeTarget(respond))(_example("single_conversation"), CONTEXT)

    turns = transcript.conversations[0].turns
    assert [(turn.id, turn.status) for turn in turns] == [("t1", "completed"), ("t2", "failed")]
    assert turns[1].metadata == {"error": "Request failed with status 502"}
    assert transcript.failure is not None
    assert transcript.failure.model_dump(exclude_none=True) == {
        "phase": "agent_call",
        "message": "Request failed with status 502",
        "conversation_id": "default",
        "turn_id": "t2",
    }


@pytest.mark.asyncio
async def test_start_conversation_failure_is_an_agent_call_failure() -> None:
    transcript = await create_conversation_task(FakeTarget(fail_start=True))(_example("single_conversation"), CONTEXT)
    assert transcript.failure is not None
    assert (transcript.failure.phase, transcript.failure.conversation_id) == ("agent_call", "default")


@pytest.mark.asyncio
async def test_next_message_failure_is_recorded() -> None:
    def next_turn(context: UserPolicyContext) -> UserTurn | None:
        if context.history:
            raise RuntimeError("policy broke")
        return UserTurn(id="r1", message="hello")

    transcript = await create_conversation_task(FakeTarget(), user_policy=reactive(next_turn))(
        _example("legacy_output"), CONTEXT
    )
    assert transcript.failure is not None
    assert (transcript.failure.phase, transcript.failure.message) == ("next_message", "policy broke")
    assert [turn.id for turn in transcript.conversations[0].turns] == ["r1"]


@pytest.mark.asyncio
async def test_repeated_turn_id_from_a_policy_is_a_next_message_failure() -> None:
    transcript = await create_conversation_task(
        FakeTarget(), user_policy=reactive(lambda context: UserTurn(id="same", message="again"))
    )(_example("legacy_output"), CONTEXT)
    assert transcript.failure is not None and transcript.failure.phase == "next_message"
    assert 'repeated turn id "same"' in transcript.failure.message


@pytest.mark.asyncio
async def test_teardown_failure_is_recorded_only_without_an_earlier_failure() -> None:
    def fail(context: HookContext) -> None:
        raise RuntimeError("cleanup failed")

    transcript = await create_conversation_task(FakeTarget(), hooks=ConversationHooks(after_example=fail))(
        _example("legacy_output"), CONTEXT
    )
    assert transcript.failure is not None
    assert transcript.failure.model_dump(exclude_none=True) == {"phase": "teardown", "message": "cleanup failed"}
    assert len(transcript.conversations[0].turns) == 2

    def broken(request: ConversationTurnRequest) -> ConversationTurnResult:
        raise RuntimeError("agent down")

    transcript = await create_conversation_task(FakeTarget(broken), hooks=ConversationHooks(after_example=fail))(
        _example("legacy_output"), CONTEXT
    )
    assert transcript.failure is not None and transcript.failure.phase == "agent_call"


@pytest.mark.asyncio
async def test_confirmations_are_approved_within_the_turn() -> None:
    confirmation = {"id": "p1", "type": "confirmation"}

    def respond(request: ConversationTurnRequest) -> ConversationTurnResult:
        if request.prompt_responses is None:
            return _reply(
                "",
                prompts=[confirmation],
                steps=[{"step": 1}],
                trace_ids=["trace-a"],
                usage=ConversationTurnUsage(input_tokens=5, output_tokens=1),
            )
        return _reply(
            "Rule created",
            steps=[{"step": 2}],
            trace_ids=["trace-b"],
            usage=ConversationTurnUsage(input_tokens=7, output_tokens=3, cached_input_tokens=2),
        )

    target = FakeTarget(respond)
    example: ExampleWithId = ExampleWithId(id="ex-1", input={"turns": [{"id": "t1", "message": "Create a rule."}]})
    transcript = await create_conversation_task(target)(example, CONTEXT)

    assert [request.prompt_responses for request in target.requests] == [None, {"p1": {"allow": True}}]
    assert all(request.turn_id == "t1" for request in target.requests)
    turn = transcript.conversations[0].turns[0]
    assert turn.reply == "Rule created"
    assert turn.steps == [{"step": 1}, {"step": 2}]
    assert turn.trace_ids == ["trace-a", "trace-b"]
    assert turn.metadata == {"usage": {"inputTokens": 12, "outputTokens": 4, "cachedInputTokens": 2}}


@pytest.mark.asyncio
async def test_without_auto_confirm_the_prompts_stay_pending() -> None:
    target = FakeTarget(lambda request: _reply("", prompts=[{"id": "p1", "type": "confirmation"}]))
    example: ExampleWithId = ExampleWithId(id="ex-1", input={"turns": [{"id": "t1", "message": "Create a rule."}]})
    transcript = await create_conversation_task(target, prompts=PromptPolicy(auto_confirm=False))(example, CONTEXT)

    assert len(target.requests) == 1
    assert transcript.conversations[0].turns[0].metadata == {"pending_prompts": [{"id": "p1", "type": "confirmation"}]}


@pytest.mark.asyncio
async def test_a_question_is_answered_by_the_next_scripted_message_keeping_its_turn_id() -> None:
    question = {"id": "q", "type": "ask_user_question", "questions": [{"question": "Which index?"}]}

    def respond(request: ConversationTurnRequest) -> ConversationTurnResult:
        return _reply("Which index?", prompts=[question]) if request.turn_id == "t1" else _reply("Done")

    target = FakeTarget(respond)
    transcript = await create_conversation_task(target)(_example("legacy_output"), CONTEXT)

    assert [(request.turn_id, request.prompt_responses) for request in target.requests] == [
        ("t1", None),
        ("t2", {"q": {"answers": [{"custom": "Yes, go ahead."}]}}),
    ]
    assert [turn.id for turn in transcript.conversations[0].turns] == ["t1", "t2"]
    assert transcript.failure is None


@pytest.mark.asyncio
async def test_a_turn_past_its_deadline_is_aborted() -> None:
    async def slow(
        request: ConversationTurnRequest, params: StartConversationParams, target_conversation_id: str | None
    ) -> dict[str, Any]:
        await asyncio.sleep(10)
        return {"reply": "too late"}

    transcript = await create_conversation_task(CustomTarget("slow", slow), turn_timeout_s=0.05)(
        _example("single_conversation"), CONTEXT
    )

    turn = transcript.conversations[0].turns[0]
    assert turn.status == "aborted"
    assert transcript.failure is not None
    assert (transcript.failure.phase, transcript.failure.turn_id) == ("agent_call", "t1")


@pytest.mark.asyncio
async def test_the_example_deadline_stops_further_turns() -> None:
    async def slowish(
        request: ConversationTurnRequest, params: StartConversationParams, target_conversation_id: str | None
    ) -> dict[str, Any]:
        await asyncio.sleep(0.05)
        return {"reply": "ok"}

    transcript = await create_conversation_task(CustomTarget("slowish", slowish), example_timeout_s=0.03)(
        _example("single_conversation"), CONTEXT
    )
    turns = transcript.conversations[0].turns
    assert [turn.status for turn in turns] == ["aborted"]
    assert transcript.failure is not None and transcript.failure.phase == "agent_call"


@pytest.mark.asyncio
async def test_max_turns_bounds_the_example() -> None:
    target = FakeTarget()
    transcript = await create_conversation_task(target, max_turns=2)(_example("single_conversation"), CONTEXT)
    assert [turn.id for turn in transcript.conversations[0].turns] == ["t1", "t2"]
    assert transcript.failure is None


@pytest.mark.asyncio
async def test_reactive_policy_never_sees_expected_answers_or_reference_replies() -> None:
    seen: list[UserPolicyContext] = []

    def next_turn(context: UserPolicyContext) -> UserTurn | None:
        seen.append(context)
        if not context.history:
            return UserTurn(id="r1", message="What is Elasticsearch?")
        if context.history[-1].reply == "reply to r1":
            return UserTurn(id="r2", message="Tell me more")
        return None

    target = FakeTarget()
    transcript = await create_conversation_task(target, user_policy=reactive(next_turn, name="curious"))(
        _example("single_conversation"), CONTEXT
    )

    assert [turn.id for turn in transcript.conversations[0].turns] == ["r1", "r2"]
    assert all(context.run_key == RUN_KEY for context in seen)
    first = seen[0]
    assert [turn.id for turn in first.scripted_turns] == ["t1", "t2", "t3"]
    serialized = repr(seen)
    for hidden in ("A search engine.", "Elastic.", "A distributed search and analytics engine.", "open licenses"):
        assert hidden not in serialized
    assert not any(hasattr(turn, "reference_reply") for turn in first.scripted_turns)


class FakeInferenceClient:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []

    async def chat_completion(self, messages: list[dict[str, Any]], **_: Any) -> ChatCompletionResponse:
        self.calls.append(messages)
        return ChatCompletionResponse(
            message=ChatMessage(role="assistant", content=f"answer {len(self.calls)}"),
            usage={"prompt_tokens": 3, "completion_tokens": 1},
        )


@pytest.mark.asyncio
async def test_model_connector_target_in_live_and_fixed_history_modes() -> None:
    live_client = FakeInferenceClient()
    live = ModelConnectorTarget(live_client, system="Be brief.")
    transcript = await create_conversation_task(live)(_example("single_conversation"), CONTEXT)
    assert transcript.failure is None
    assert live_client.calls[1] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is Elasticsearch?"},
        {"role": "assistant", "content": "answer 1"},
        {"role": "user", "content": "Who makes it?"},
    ]
    assert transcript.conversations[0].turns[0].metadata == {"usage": {"inputTokens": 3, "outputTokens": 1}}

    fixed_client = FakeInferenceClient()
    fixed = ModelConnectorTarget(fixed_client, mode="fixed_history")
    transcript = await create_conversation_task(fixed)(_example("single_conversation"), CONTEXT)
    assert transcript.failure is None
    assert fixed_client.calls[2][1:4] == [
        {"role": "assistant", "content": "A search engine."},
        {"role": "user", "content": "Who makes it?"},
        {"role": "assistant", "content": "Elastic."},
    ]

    missing_client = FakeInferenceClient()
    missing = ModelConnectorTarget(missing_client, mode="fixed_history")
    transcript = await create_conversation_task(missing)(_example("legacy_output"), CONTEXT)
    assert transcript.failure is not None
    assert 'needs a reference_reply for turn "t1"' in transcript.failure.message
