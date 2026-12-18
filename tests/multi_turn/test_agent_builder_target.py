# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Agent Builder target against a mocked Kibana: one `converse/async` per turn, never resent."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx
import pytest

from elastic_evals.integrations.agent_builder import (
    AgentBuilderClient,
    AgentBuilderError,
    is_execution_already_exists_error,
)
from elastic_evals.multi_turn import (
    AgentBuilderTarget,
    ConversationTurnRequest,
    ConversationTurnResult,
    RunKey,
    StartConversationParams,
)

KIBANA = "http://kibana.test"
RUN_KEY = RunKey(execution_id="run-1", model="model-a", example_id="ex-1", repetition=0)
STORED_ROUND = {
    "status": "completed",
    "response": {"message": "Ana works on checkout."},
    "steps": [{"type": "tool_call", "tool_id": "search"}],
    "trace_id": ["0af7651916cd43dd8448eb211c80319c", "1bf7651916cd43dd8448eb211c80319d"],
    "model_usage": {"input_tokens": 120, "output_tokens": 30, "cached_input_tokens": 10},
}

Handler = Callable[[httpx.Request], Awaitable[httpx.Response]]


def _sse(*events: tuple[str, dict[str, Any]]) -> bytes:
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


COMPLETE_STREAM = _sse(
    ("conversation_id_set", {"data": {"conversation_id": "conv-1"}}),
    ("message_chunk", {"data": {"text_chunk": "Ana"}}),
    ("round_complete", {"data": {}}),
)


class FakeKibana:
    """Routes requests by method and path; `converse` and `follow` decide how turns behave."""

    def __init__(
        self, *, converse: Handler, follow: Handler | None = None, round_: dict[str, Any] | None = None
    ) -> None:
        self.converse = converse
        self.follow = follow
        self.round = round_ if round_ is not None else STORED_ROUND
        self.requests: list[httpx.Request] = []

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if request.method == "POST" and path == "/api/agent_builder/conversations":
            return httpx.Response(200, json={"id": "conv-1"})
        if request.method == "POST" and path == "/api/agent_builder/converse/async":
            return await self.converse(request)
        if request.method == "GET" and path.endswith("/follow"):
            assert self.follow is not None, "unexpected follow"
            return await self.follow(request)
        if request.method == "POST" and path.endswith("/abort"):
            return httpx.Response(200, json={})
        if request.method == "GET" and path == "/api/agent_builder/conversations/conv-1":
            return httpx.Response(200, json={"id": "conv-1", "rounds": [{"status": "completed"}, self.round]})
        return httpx.Response(404, json={"message": f"no route for {request.method} {path}"})

    def calls(self, method: str, suffix: str) -> list[httpx.Request]:
        return [request for request in self.requests if request.method == method and request.url.path.endswith(suffix)]


@pytest.fixture
def install(monkeypatch: pytest.MonkeyPatch) -> Callable[[FakeKibana], None]:
    real_client = httpx.AsyncClient

    def _install(kibana: FakeKibana) -> None:
        transport = httpx.MockTransport(kibana.handle)
        monkeypatch.setattr(
            httpx, "AsyncClient", lambda *args, **kwargs: real_client(*args, transport=transport, **kwargs)
        )

    return _install


def _target(**overrides: Any) -> AgentBuilderTarget:
    options: dict[str, Any] = {"reconnect_delay_s": 0.0, "create_execution_id": lambda: "exec-1"}
    options.update(overrides)
    return AgentBuilderTarget(AgentBuilderClient(KIBANA, api_key="key"), "elastic-ai-agent", **options)


async def _send(target: AgentBuilderTarget, *, timeout: float = 5.0, **request: Any) -> ConversationTurnResult:
    session = await target.start_conversation(StartConversationParams(run_key=RUN_KEY, conversation_id="question"))
    deadline = asyncio.get_running_loop().time() + timeout
    return await session.send_turn(
        ConversationTurnRequest(
            turn_id="q1", message="Who works on checkout?", history=[], deadline=deadline, **request
        )
    )


async def _complete(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=COMPLETE_STREAM)


@pytest.mark.asyncio
async def test_a_turn_creates_the_conversation_and_reads_the_stored_round(
    install: Callable[[FakeKibana], None],
) -> None:
    kibana = FakeKibana(converse=_complete)
    install(kibana)

    result = await _send(_target(connector_id="connector-1"))

    assert result.status == "completed"
    assert result.reply == "Ana works on checkout."
    assert result.steps == [{"type": "tool_call", "tool_id": "search"}]
    assert result.trace_ids == ["0af7651916cd43dd8448eb211c80319c", "1bf7651916cd43dd8448eb211c80319d"]
    assert result.usage is not None and (result.usage.input_tokens, result.usage.cached_input_tokens) == (120, 10)
    assert result.prompts == []

    created = json.loads(kibana.calls("POST", "/conversations")[0].content)
    assert created == {
        "agent_id": "elastic-ai-agent",
        "title": "eval ex-1 / question / rep 0",
        "access_control": {"access_mode": "private"},
    }
    [converse] = kibana.calls("POST", "/converse/async")
    assert json.loads(converse.content) == {
        "agent_id": "elastic-ai-agent",
        "execution_id": "exec-1",
        "input": "Who works on checkout?",
        "connector_id": "connector-1",
        "conversation_id": "conv-1",
    }
    assert converse.headers["Authorization"] == "ApiKey key"


@pytest.mark.asyncio
async def test_a_single_trace_id_and_pending_prompts_are_read(install: Callable[[FakeKibana], None]) -> None:
    prompt = {"id": "p1", "type": "confirmation"}
    install(
        FakeKibana(
            converse=_complete,
            round_={
                "status": "awaiting_prompt",
                "trace_id": "2cf7651916cd43dd8448eb211c80319e",
                "pending_prompts": [prompt],
            },
        )
    )
    result = await _send(_target())
    assert result.trace_ids == ["2cf7651916cd43dd8448eb211c80319e"]
    assert result.prompts == [prompt]
    assert result.usage is None


@pytest.mark.asyncio
async def test_prompt_responses_are_sent_instead_of_the_input(install: Callable[[FakeKibana], None]) -> None:
    kibana = FakeKibana(converse=_complete)
    install(kibana)
    await _send(_target(), prompt_responses={"p1": {"allow": True}})
    body = json.loads(kibana.calls("POST", "/converse/async")[0].content)
    assert body["prompts"] == {"p1": {"allow": True}}
    assert "input" not in body


@pytest.mark.asyncio
async def test_a_dropped_connection_follows_the_execution_without_resending(
    install: Callable[[FakeKibana], None],
) -> None:
    async def dropped(request: httpx.Request) -> httpx.Response:
        async def body() -> AsyncIterator[bytes]:
            yield _sse(("conversation_id_set", {"data": {"conversation_id": "conv-1"}}))
            raise httpx.ReadError("connection reset")

        return httpx.Response(200, content=body())

    async def follow(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse(("round_complete", {"data": {}})))

    kibana = FakeKibana(converse=dropped, follow=follow)
    install(kibana)

    result = await _send(_target())

    assert result.status == "completed"
    assert len(kibana.calls("POST", "/converse/async")) == 1
    [followed] = kibana.calls("GET", "/follow")
    assert followed.url.path == "/internal/agent_builder/executions/exec-1/follow"
    assert followed.url.params["since"] == "1"


@pytest.mark.asyncio
async def test_a_connection_error_before_the_response_follows_the_execution(
    install: Callable[[FakeKibana], None],
) -> None:
    async def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    kibana = FakeKibana(converse=refused, follow=_complete)
    install(kibana)

    result = await _send(_target())

    assert result.status == "completed"
    assert len(kibana.calls("POST", "/converse/async")) == 1
    assert kibana.calls("GET", "/follow")[0].url.params["since"] == "0"


@pytest.mark.asyncio
async def test_an_already_exists_rejection_follows_the_original_turn(install: Callable[[FakeKibana], None]) -> None:
    async def exists(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"statusCode": 400, "message": "Execution with id exec-1 already exists"})

    kibana = FakeKibana(converse=exists, follow=_complete)
    install(kibana)

    result = await _send(_target())

    assert result.status == "completed"
    assert len(kibana.calls("POST", "/converse/async")) == 1
    assert len(kibana.calls("GET", "/follow")) == 1


@pytest.mark.parametrize(
    ("status", "body"),
    [(500, {"message": "Internal Server Error"}), (400, {"message": "Invalid agent id"})],
)
@pytest.mark.asyncio
async def test_other_http_errors_fail_the_turn_without_resending(
    install: Callable[[FakeKibana], None], status: int, body: dict[str, Any]
) -> None:
    async def rejected(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body)

    kibana = FakeKibana(converse=rejected)
    install(kibana)

    result = await _send(_target())

    assert result.status == "failed"
    assert result.error is not None and str(status) in result.error
    assert len(kibana.calls("POST", "/converse/async")) == 1
    assert kibana.calls("GET", "/follow") == []


@pytest.mark.asyncio
async def test_a_turn_past_its_deadline_is_aborted(install: Callable[[FakeKibana], None]) -> None:
    async def hangs(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(10)
        return httpx.Response(200, content=COMPLETE_STREAM)

    kibana = FakeKibana(converse=hangs, round_={"status": "aborted", "response": {"message": "partial"}})
    install(kibana)

    result = await _send(_target(), timeout=0.05)

    assert result.status == "aborted"
    assert result.error == "The turn passed its deadline"
    assert result.reply == "partial"
    [abort] = kibana.calls("POST", "/abort")
    assert abort.url.path == "/internal/agent_builder/executions/exec-1/abort"
    assert abort.url.params["wait_for_terminal"] == "true"
    assert len(kibana.calls("POST", "/converse/async")) == 1


@pytest.mark.asyncio
async def test_an_error_event_fails_the_turn(install: Callable[[FakeKibana], None]) -> None:
    async def errors(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=_sse(("error", {"error": {"code": "internalError", "message": "model failed"}}))
        )

    install(FakeKibana(converse=errors))
    result = await _send(_target())
    assert (result.status, result.error) == ("failed", "model failed")


@pytest.mark.asyncio
async def test_an_interrupted_round_is_aborted(install: Callable[[FakeKibana], None]) -> None:
    async def interrupted(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse(("round_interrupted", {"data": {}})))

    install(FakeKibana(converse=interrupted))
    result = await _send(_target())
    assert (result.status, result.error) == ("aborted", "The turn was interrupted")


@pytest.mark.asyncio
async def test_a_lost_connection_fails_after_the_reconnects(install: Callable[[FakeKibana], None]) -> None:
    async def silent(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"")

    kibana = FakeKibana(converse=silent, follow=silent)
    install(kibana)

    result = await _send(_target(max_reconnects=2))

    assert result.status == "failed"
    assert result.error == "Lost the connection to execution exec-1 after 2 reconnects"
    assert len(kibana.calls("GET", "/follow")) == 2
    assert len(kibana.calls("POST", "/converse/async")) == 1


def test_is_execution_already_exists_error() -> None:
    assert is_execution_already_exists_error(
        AgentBuilderError(
            message='failed with 400: {"message": "Execution with id abc already exists"}', status_code=400
        )
    )
    assert not is_execution_already_exists_error(AgentBuilderError(message="Agent already exists", status_code=400))
    assert not is_execution_already_exists_error(
        AgentBuilderError(message="Execution with id abc already exists", status_code=409)
    )
    assert not is_execution_already_exists_error(RuntimeError("Execution with id abc already exists"))
