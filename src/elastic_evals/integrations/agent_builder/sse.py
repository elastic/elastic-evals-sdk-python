# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Server-sent events reader for Agent Builder execution streams."""

from __future__ import annotations

import json
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ServerSentEvent:
    event: str
    data: Any


def _parse_data(lines: list[str]) -> Any:
    raw = "\n".join(lines)
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _to_event(block: str) -> ServerSentEvent | None:
    event = "message"
    data_lines: list[str] = []
    for line in block.split("\n"):
        # Lines starting with ':' are comments, such as keep-alives.
        if not line or line.startswith(":"):
            continue
        field, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if field == "event":
            event = value
        elif field == "data":
            data_lines.append(value)
    return ServerSentEvent(event=event, data=_parse_data(data_lines)) if data_lines else None


async def read_server_sent_events(chunks: AsyncIterable[str]) -> AsyncIterator[ServerSentEvent]:
    """Read server-sent events from a text stream, such as `httpx.Response.aiter_text()`."""
    buffer = ""
    async for chunk in chunks:
        buffer += chunk.replace("\r\n", "\n").replace("\r", "\n")
        block, separator, rest = buffer.partition("\n\n")
        while separator:
            event = _to_event(block)
            buffer = rest
            if event is not None:
                yield event
            block, separator, rest = buffer.partition("\n\n")
    last = _to_event(buffer)
    if last is not None:
        yield last
