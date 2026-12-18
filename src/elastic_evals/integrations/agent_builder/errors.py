# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License 2.0;
# you may not use this file except in compliance with the Elastic License 2.0.

"""Errors for the Kibana Agent Builder integration."""

from __future__ import annotations

import re

from elastic_evals.api.errors import KibanaAPIError

_EXECUTION_ALREADY_EXISTS = re.compile(r"Execution with id \S+ already exists")


class AgentBuilderError(KibanaAPIError):
    """Error raised by the Kibana Agent Builder API."""


def is_execution_already_exists_error(error: BaseException) -> bool:
    """Whether an error is Agent Builder's 400 for a repeated execution id."""
    return (
        isinstance(error, KibanaAPIError)
        and error.status_code == 400
        and _EXECUTION_ALREADY_EXISTS.search(error.message) is not None
    )
