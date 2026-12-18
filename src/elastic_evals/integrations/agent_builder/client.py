# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Client for the Kibana Agent Builder public API."""

from __future__ import annotations

from collections.abc import AsyncIterable
from typing import Any, NoReturn
from urllib.parse import quote

import httpx

from elastic_evals.api.response import raise_kibana_error
from elastic_evals.api.retry import retry_kibana_api_call
from elastic_evals.integrations.agent_builder.constants import (
    AGENT_URL,
    AGENTS_URL,
    CONVERSATION_URL,
    CONVERSATIONS_URL,
    CONVERSE_ASYNC_URL,
    CONVERSE_URL,
    EXECUTION_ABORT_URL,
    EXECUTION_FOLLOW_URL,
    TOOL_URL,
    TOOLS_URL,
)
from elastic_evals.integrations.agent_builder.errors import AgentBuilderError, is_execution_already_exists_error
from elastic_evals.integrations.agent_builder.headers import build_agent_builder_headers
from elastic_evals.integrations.agent_builder.models import (
    AgentResponse,
    ConverseResponse,
    CreateAgentRequest,
    CreateToolRequest,
    ExecutionError,
    ExecutionMode,
    ExecutionStream,
    ExecutionTerminal,
    ToolResponse,
    UpdateAgentConfiguration,
    UpdateAgentRequest,
    UpdateToolRequest,
)
from elastic_evals.integrations.agent_builder.sse import read_server_sent_events
from elastic_evals.utils.logging import log

logger = log.getChild(__name__)

__all__ = ["AgentBuilderClient", "is_execution_already_exists_error"]

_TERMINAL_EVENTS: dict[str, ExecutionTerminal] = {
    "round_complete": "round_complete",
    "round_interrupted": "round_interrupted",
    "error": "error",
}
_CONVERSATION_ID_EVENTS: frozenset[str] = frozenset({"conversation_id_set", "conversation_created"})


def _is_already_exists(error: AgentBuilderError) -> bool:
    return error.status_code == 400 and "already exists" in error.message.lower()


async def _consume_execution_stream(chunks: AsyncIterable[str], *, since: int) -> ExecutionStream:
    """Read an execution's events until the stream ends; a read error is a dropped connection."""
    stream = ExecutionStream(event_count=since)
    try:
        async for event in read_server_sent_events(chunks):
            stream.event_count += 1
            data = event.data
            payload = data.get("data") if isinstance(data, dict) and "data" in data else data
            if event.event in _CONVERSATION_ID_EVENTS and isinstance(payload, dict):
                conversation_id = payload.get("conversation_id")
                if isinstance(conversation_id, str):
                    stream.conversation_id = conversation_id
            terminal = _TERMINAL_EVENTS.get(event.event)
            if terminal is not None:
                stream.terminal = terminal
                if terminal == "error":
                    error = data.get("error") if isinstance(data, dict) else None
                    error = error if isinstance(error, dict) else {}
                    stream.error = ExecutionError(
                        code=error.get("code") if isinstance(error.get("code"), str) else None,
                        message=str(error.get("message") or "Agent Builder error"),
                    )
    except httpx.HTTPError as error:
        logger.warning("Agent Builder execution stream ended early: %s", error)
    return stream


class AgentBuilderClient:
    def __init__(
        self,
        kibana_url: str,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.kibana_url = kibana_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    async def create_tool(
        self,
        request: CreateToolRequest,
        *,
        update_if_exists: bool = False,
    ) -> ToolResponse:
        """Create a tool, optionally updating an existing tool with the same ID."""
        existing = await self.get_tool(request.id)
        if existing is not None:
            return await self._use_or_update_tool(
                existing,
                request,
                update_if_exists=update_if_exists,
            )

        try:
            created = await self._create_tool(request)
        except AgentBuilderError as error:
            if not _is_already_exists(error):
                raise
            existing = await self.get_tool(request.id)
            if existing is None:
                raise
            return await self._use_or_update_tool(
                existing,
                request,
                update_if_exists=update_if_exists,
            )

        logger.info("Created Agent Builder tool '%s'", request.id)
        return created

    @retry_kibana_api_call
    async def _create_tool(self, request: CreateToolRequest) -> ToolResponse:
        url = f"{self.kibana_url}{TOOLS_URL}"
        headers = build_agent_builder_headers(self.api_key)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, json=request.model_dump(exclude_none=True), headers=headers)

        if response.is_success:
            return ToolResponse.model_validate(
                self._parse_success_body(response, context=f"create tool '{request.id}'")
            )

        self._raise_error(response, context=f"create tool '{request.id}'")

    @retry_kibana_api_call
    async def get_tool(self, tool_id: str) -> ToolResponse | None:
        """Fetch a tool by id, or None if it does not exist."""
        url = f"{self.kibana_url}{TOOL_URL.format(tool_id=tool_id)}"
        headers = build_agent_builder_headers(self.api_key)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(url, headers=headers)

        if response.status_code == 404:
            return None
        if response.is_success:
            return ToolResponse.model_validate(self._parse_success_body(response, context=f"get tool '{tool_id}'"))

        self._raise_error(response, context=f"get tool '{tool_id}'")

    @retry_kibana_api_call
    async def update_tool(
        self,
        tool_id: str,
        request: UpdateToolRequest,
    ) -> ToolResponse:
        """Update an existing tool."""
        url = f"{self.kibana_url}{TOOL_URL.format(tool_id=tool_id)}"
        headers = build_agent_builder_headers(self.api_key)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.put(url, json=request.model_dump(exclude_none=True), headers=headers)

        if response.is_success:
            return ToolResponse.model_validate(self._parse_success_body(response, context=f"update tool '{tool_id}'"))

        self._raise_error(response, context=f"update tool '{tool_id}'")

    async def _use_or_update_tool(
        self,
        existing: ToolResponse,
        request: CreateToolRequest,
        *,
        update_if_exists: bool,
    ) -> ToolResponse:
        if not update_if_exists:
            logger.info("Agent Builder tool '%s' already exists; using it", request.id)
            return existing
        if existing.type is not None and existing.type != request.type:
            raise ValueError(
                f"Cannot update Agent Builder tool '{request.id}' from type '{existing.type}' to '{request.type}'"
            )
        logger.info("Agent Builder tool '%s' already exists; updating it", request.id)
        return await self.update_tool(
            request.id,
            UpdateToolRequest(
                description=request.description,
                tags=request.tags,
                configuration=request.configuration,
            ),
        )

    async def create_agent(
        self,
        request: CreateAgentRequest,
        *,
        update_if_exists: bool = False,
    ) -> AgentResponse:
        """Create an agent, optionally updating an existing agent with the same ID."""
        existing = await self.get_agent(request.id)
        if existing is not None:
            return await self._use_or_update_agent(
                existing,
                request,
                update_if_exists=update_if_exists,
            )

        try:
            created = await self._create_agent(request)
        except AgentBuilderError as error:
            if not _is_already_exists(error):
                raise
            existing = await self.get_agent(request.id)
            if existing is None:
                raise
            return await self._use_or_update_agent(
                existing,
                request,
                update_if_exists=update_if_exists,
            )

        logger.info("Created Agent Builder agent '%s'", request.id)
        return created

    @retry_kibana_api_call
    async def _create_agent(self, request: CreateAgentRequest) -> AgentResponse:
        url = f"{self.kibana_url}{AGENTS_URL}"
        headers = build_agent_builder_headers(self.api_key)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, json=request.model_dump(exclude_none=True), headers=headers)

        if response.is_success:
            return AgentResponse.model_validate(
                self._parse_success_body(response, context=f"create agent '{request.id}'")
            )

        self._raise_error(response, context=f"create agent '{request.id}'")

    @retry_kibana_api_call
    async def get_agent(self, agent_id: str) -> AgentResponse | None:
        """Fetch an agent and its metadata by ID, or None if it does not exist."""
        url = f"{self.kibana_url}{AGENT_URL.format(agent_id=agent_id)}"
        headers = build_agent_builder_headers(self.api_key)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(url, headers=headers)

        if response.status_code == 404 or response.status_code == 204:  # status codes for not found and no content
            return None
        if response.is_success:
            return AgentResponse.model_validate(self._parse_success_body(response, context=f"get agent '{agent_id}'"))

        self._raise_error(response, context=f"get agent '{agent_id}'")

    @retry_kibana_api_call
    async def update_agent(
        self,
        agent_id: str,
        request: UpdateAgentRequest,
    ) -> AgentResponse:
        """Update an existing agent."""
        url = f"{self.kibana_url}{AGENT_URL.format(agent_id=agent_id)}"
        headers = build_agent_builder_headers(self.api_key)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.put(url, json=request.model_dump(exclude_none=True), headers=headers)

        if response.is_success:
            return AgentResponse.model_validate(
                self._parse_success_body(response, context=f"update agent '{agent_id}'")
            )

        self._raise_error(response, context=f"update agent '{agent_id}'")

    async def _use_or_update_agent(
        self,
        existing: AgentResponse,
        request: CreateAgentRequest,
        *,
        update_if_exists: bool,
    ) -> AgentResponse:
        if not update_if_exists:
            logger.info("Agent Builder agent '%s' already exists; using it", request.id)
            return existing
        logger.info("Agent Builder agent '%s' already exists; updating it", request.id)
        return await self.update_agent(
            request.id,
            UpdateAgentRequest(
                name=request.name,
                description=request.description,
                configuration=UpdateAgentConfiguration.model_validate(
                    request.configuration.model_dump(exclude_none=True)
                ),
                avatar_color=request.avatar_color,
                avatar_symbol=request.avatar_symbol,
                labels=request.labels,
            ),
        )

    @retry_kibana_api_call
    async def call_converse(
        self,
        input_text: str,
        *,
        agent_id: str | None = None,
        connector_id: str | None = None,
        conversation_id: str | None = None,
    ) -> ConverseResponse:
        """Send a message to an Agent Builder agent."""
        url = f"{self.kibana_url}{CONVERSE_URL}"
        headers = build_agent_builder_headers(self.api_key)
        request_body = {
            "input": input_text,
            "_execution_mode": "local",
            **({"agent_id": agent_id} if agent_id is not None else {}),
            **({"connector_id": connector_id} if connector_id is not None else {}),
            **({"conversation_id": conversation_id} if conversation_id is not None else {}),
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, json=request_body, headers=headers)

        if not response.is_success:
            self._raise_error(response, context="call converse")

        payload = self._parse_success_body(response, context="call converse")
        response_payload = payload.get("response")
        if not isinstance(response_payload, dict):
            logger.warning(
                "Expected Agent Builder converse response to be a dict, got %s",
                type(response_payload).__name__,
            )
            response_payload = {}
        steps = payload.get("steps")
        if not isinstance(steps, list):
            logger.warning(
                "Expected Agent Builder converse steps to be a list, got %s",
                type(steps).__name__,
            )
            steps = []

        return ConverseResponse(
            message=response_payload.get("message") or "",
            steps=steps,
            structured_output=response_payload.get("structured_output"),
            conversation_id=payload.get("conversation_id"),
            trace_id=payload.get("trace_id"),
        )

    @retry_kibana_api_call
    async def create_conversation(self, *, agent_id: str, title: str) -> str:
        """Create a private conversation with an agent and return its id."""
        url = f"{self.kibana_url}{CONVERSATIONS_URL}"
        headers = build_agent_builder_headers(self.api_key)
        request_body = {"agent_id": agent_id, "title": title, "access_control": {"access_mode": "private"}}

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, json=request_body, headers=headers)

        if not response.is_success:
            self._raise_error(response, context=f"create conversation for agent '{agent_id}'")
        payload = self._parse_success_body(response, context="create conversation")
        conversation_id = payload.get("id") if isinstance(payload, dict) else None
        if not isinstance(conversation_id, str) or not conversation_id:
            raise AgentBuilderError(
                message="Agent Builder request failed (create conversation): the response has no conversation id",
                status_code=response.status_code,
                body=payload,
            )
        return conversation_id

    @retry_kibana_api_call
    async def get_conversation(self, conversation_id: str) -> dict[str, Any]:
        """Load a stored conversation, including its rounds."""
        url = f"{self.kibana_url}{CONVERSATION_URL.format(conversation_id=quote(conversation_id, safe=''))}"
        headers = build_agent_builder_headers(self.api_key)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(url, headers=headers)

        if not response.is_success:
            self._raise_error(response, context=f"get conversation '{conversation_id}'")
        payload = self._parse_success_body(response, context=f"get conversation '{conversation_id}'")
        return payload if isinstance(payload, dict) else {}

    async def start_turn(
        self,
        *,
        agent_id: str,
        execution_id: str,
        input_text: str,
        conversation_id: str | None = None,
        prompt_responses: dict[str, Any] | None = None,
        connector_id: str | None = None,
        execution_mode: ExecutionMode | None = None,
    ) -> ExecutionStream:
        """Start a turn through `converse/async` under a client-generated execution id and read its events.

        Never retried, so a turn is not started twice. A read error after the request was
        accepted is reported as a stream without `terminal`; follow the execution to recover.
        Prompt responses, when given, are sent instead of the input.
        """
        request_body: dict[str, Any] = {
            "agent_id": agent_id,
            "execution_id": execution_id,
            **({"prompts": prompt_responses} if prompt_responses is not None else {"input": input_text}),
            **({"connector_id": connector_id} if connector_id is not None else {}),
            **({"_execution_mode": execution_mode} if execution_mode is not None else {}),
            **({"conversation_id": conversation_id} if conversation_id is not None else {}),
        }
        return await self._read_execution(
            "POST",
            f"{self.kibana_url}{CONVERSE_ASYNC_URL}",
            context=f"start turn '{execution_id}'",
            json=request_body,
        )

    async def follow_execution(self, execution_id: str, *, since: int = 0) -> ExecutionStream:
        """Reconnect to a running or finished turn, skipping the `since` events already read."""
        url = f"{self.kibana_url}{EXECUTION_FOLLOW_URL.format(execution_id=quote(execution_id, safe=''))}"
        return await self._read_execution(
            "GET",
            url,
            context=f"follow execution '{execution_id}'",
            params={"since": since},
            since=since,
        )

    @retry_kibana_api_call
    async def abort_execution(self, execution_id: str) -> None:
        """Stop a running turn and wait until the interruption is recorded on the conversation."""
        url = f"{self.kibana_url}{EXECUTION_ABORT_URL.format(execution_id=quote(execution_id, safe=''))}"
        headers = build_agent_builder_headers(self.api_key)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, params={"wait_for_terminal": "true"}, headers=headers)

        if not response.is_success:
            self._raise_error(response, context=f"abort execution '{execution_id}'")

    async def _read_execution(
        self,
        method: str,
        url: str,
        *,
        context: str,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        since: int = 0,
    ) -> ExecutionStream:
        headers = build_agent_builder_headers(self.api_key)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(method, url, json=json, params=params, headers=headers) as response:
                if not response.is_success:
                    await response.aread()
                    self._raise_error(response, context=context)
                return await _consume_execution_stream(response.aiter_text(), since=since)

    def _raise_error(self, response: httpx.Response, *, context: str) -> NoReturn:
        raise_kibana_error(
            response,
            error_cls=AgentBuilderError,
            context="Agent Builder request",
            operation=context,
            logger=logger,
        )

    def _parse_success_body(self, response: httpx.Response, *, context: str) -> Any:
        try:
            return response.json()
        except ValueError as error:
            logger.error(
                "Agent Builder request succeeded (%s) with %s but returned an invalid response body: %s",
                context,
                response.status_code,
                error,
            )
            raise
