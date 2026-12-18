# elastic-evals

[![License](https://img.shields.io/badge/License-Elastic%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

Python SDK for running offline LLM evaluations with Kibana connectors, Kibana evals API ingestion,
and OpenTelemetry tracing. This mirrors the `kbn-evals` framework used in Kibana, adapted
to a Python-first workflow.

## Features

- **Experiment runner** with configurable concurrency and repetitions
- **Built-in evaluators** for correctness, groundedness, and criteria
- **Score ingestion** through Kibana evals plugin and its APIs
- **OpenTelemetry tracing** with OTLP/HTTP endpoint configuration
- **Optional CLI** (`elastic-evals[runner]`) for `run` and `list`
- **Suite discovery plugins** via Python entry points in the runner package

## Installation

This package is not yet published to PyPI. Install directly from GitHub:

### Using uv (recommended)

Existing environment (notebooks, a venv that already exists):

```bash
# Core SDK
uv pip install "git+https://github.com/elastic/elastic-evals-sdk-python.git"

# SDK + CLI runner
uv pip install "elastic-evals[runner] @ git+https://github.com/elastic/elastic-evals-sdk-python.git"
```

Google Colab (caps OpenTelemetry so it stays compatible with preinstalled `google-adk`):

```bash
uv pip install "elastic-evals[colab] @ git+https://github.com/elastic/elastic-evals-sdk-python.git"
```

For a uv project (a directory that already has pyproject.toml):

```bash
# Core SDK
uv add "git+https://github.com/elastic/elastic-evals-sdk-python.git"

# SDK + CLI runner
uv add "elastic-evals[runner] @ git+https://github.com/elastic/elastic-evals-sdk-python.git"
```

### Using pip

```bash
# Core SDK
pip install "git+https://github.com/elastic/elastic-evals-sdk-python.git"

# SDK + CLI runner
pip install "elastic-evals[runner] @ git+https://github.com/elastic/elastic-evals-sdk-python.git"

# Google Colab
pip install "elastic-evals[colab] @ git+https://github.com/elastic/elastic-evals-sdk-python.git"
```

### From source

```bash
git clone https://github.com/elastic/elastic-evals-sdk-python.git
cd elastic-evals-sdk-python
uv sync
```

## Quick start

### Run locally, no Kibana needed

The fastest way to try the SDK is a fully in-memory run. Examples stay in memory,
scores are collected in a list, and no connector or Kibana credentials are required:

```python
import asyncio

from elastic_evals.config import ElasticEvalsConfig
from elastic_evals.evaluators.base import SimpleEvaluator
from elastic_evals.executor import ElasticEvalsClient
from elastic_evals.tracing import TracingConfig
from elastic_evals.types import EvaluationDataset, EvaluationResult, EvaluatorParams, Example
from elastic_evals.utils.logging import setup_logging

setup_logging()

dataset = EvaluationDataset(
    name="example-eval",
    description="Quick start example",
    examples=[Example(input={"question": "What is 2 + 2?"}, output={"expected": "4"})],
)

async def task(example: Example) -> dict:
    return {"answer": "4"}

async def evaluator(params: EvaluatorParams) -> EvaluationResult:
    expected = (params.expected or {}).get("expected")
    answer = (params.output or {}).get("answer")
    return EvaluationResult(score=1.0 if answer == expected else 0.0)

async def main() -> None:
    client = ElasticEvalsClient.local(ElasticEvalsConfig())
    # No trace collector running? Disable tracing instead:
    # client = ElasticEvalsClient.local(ElasticEvalsConfig(tracing=TracingConfig(enabled=False)))
    result = await client.run_experiment(
        dataset=dataset,
        task=task,
        evaluators=[SimpleEvaluator(name="ExactMatch", kind="code", evaluate=evaluator)],
    )
    for run in result.evaluation_runs:
        print(run.name, run.result.score if run.result else None)

asyncio.run(main())
```

Each finished example is also available on `client.score_store.results`, including the
task output and every evaluator result for that example.

### Run against Kibana

To persist datasets and scores in Kibana, point the config at your deployment. A connector
is only needed for LLM evaluators:

```bash
export KIBANA_URL="http://elastic:changeme@localhost:5620"
export CONNECTOR_ID="your-connector-id"   # only for LLM-as-judge evaluators
```

The same code as above, with the default client instead of `local()`:

```python
async def main() -> None:
    config = ElasticEvalsConfig.from_env()
    client = ElasticEvalsClient(config)
    result = await client.run_experiment(
        dataset=dataset,
        task=task,
        evaluators=[SimpleEvaluator(name="ExactMatch", kind="code", evaluate=evaluator)],
    )
    print(f"Finished experiment {result.id} with {len(result.evaluation_runs)} runs")
```

Both clients run the same loop. They differ only in where examples come from and where
scores go: `ElasticEvalsClient(config)` uses Kibana for both, `ElasticEvalsClient.local(config)`
uses in-memory implementations. You can also mix them by passing your own `dataset_store=`
or `score_store=` to the constructor; see `DatasetStore` and `ScoreStore` in `elastic_evals.types`.

## Core concepts

### Dataset

An `EvaluationDataset` is a collection of `Example` items with input, expected output,
and optional metadata. With the default Kibana client, the dataset is upserted to Kibana
before each run as a full replacement and refreshed from Kibana's canonical examples, so
example ids come from the server. With `ElasticEvalsClient.local()`, examples are used as-is
and ids are derived from each example's content, following the same rule Kibana applies.

### Task

A task is an async function that consumes an `Example` and returns a task output
that evaluators will score.

### Evaluator

Evaluators implement `evaluate()` and return an `EvaluationResult`. They can be:

- **LLM** (LLM-as-judge): correctness, groundedness, criteria
- **CODE** (deterministic): custom evaluators via `SimpleEvaluator`

Set `direction` (`maximize`, `minimize`, `neutral`) so Kibana's run comparison knows which way is
better; without it, Kibana guesses from the name.

If an evaluator raises, the run continues. The failure is logged at error level and recorded as an
`EvaluationResult` with `score=None`, `label="error"` and the exception in `explanation`, so it
shows up alongside the other scores instead of aborting the experiment.

### Experiment

An experiment is a full evaluation run combining a dataset, task, and evaluators.
Results are stored in `RanExperiment`.

A task may take a second argument, `task(example, context)`, to receive an `ExperimentTaskContext`
with the example index, the repetition and the run key. Tasks that take only the example keep working.

## Multi-turn evaluations

A multi-turn example is one or more conversations with the agent. `create_conversation_task` runs
them, so a suite doesn't write its own loop, and returns a `Transcript` that the executor grades
turn by turn. This follows the same contract and rules as Kibana's `@kbn/evals`, so a transcript
is graded and named the same way whichever client ran it.

```python
from elastic_evals.evaluators import create_criteria_evaluator, create_latency_evaluator, with_scope
from elastic_evals.integrations.agent_builder import AgentBuilderClient
from elastic_evals.multi_turn import AgentBuilderTarget, ConversationHooks, create_conversation_task
from elastic_evals.types import EvaluationDataset, Example

dataset = EvaluationDataset(
    name="memory: sessions then a question",
    description="Earlier sessions followed by a final question",
    examples=[
        Example(
            input={
                "conversations": [
                    {"id": "session-1", "turns": [{"id": "s1-t1", "message": "My name is Ana and I work on checkout."}]},
                    {"id": "question", "turns": [{"id": "q1", "message": "Who works on checkout?"}]},
                ],
            },
            output={
                "expected": "Ana works on checkout.",
                "rubrics": ["Uses the name the user gave in the earlier session"],
                "turns": [{"id": "q1", "expected": "Ana"}],
            },
        )
    ],
)

agent_builder = AgentBuilderClient(kibana_url=config.kibana_url, api_key=config.kibana_api_key)
task = create_conversation_task(
    AgentBuilderTarget(agent_builder, "elastic-ai-agent"),
    hooks=ConversationHooks(
        before_example=lambda ctx: load_sessions(ctx.run_key),
        after_example=lambda ctx: clean_up(ctx.run_key),
    ),
)
criteria = create_criteria_evaluator(...)
await client.run_experiment(
    dataset=dataset,
    task=task,
    evaluators=[
        criteria,  # final turn
        with_scope(criteria, "turn"),  # every turn: "criteria (per turn)"
        create_latency_evaluator(client=client.get_evaluators_client()),  # summed over every turn
    ],
)
```

**Dataset.** Set `input["turns"]` for one conversation or `input["conversations"]` for several. Turn
ids must be unique across the example, because scores, expected answers and seeding data are keyed
by them. `input["turns"][i]["reference_reply"]` is the reply shown as history in fixed-history mode,
`input["seeding_data"]` (`history_ref`, `turns[]`) is passed to the hooks, `output["expected"]` is the
answer for the example, `output["turns"]` holds per-turn answers, and `output["rubrics"]` are
per-example criteria. The models are in `elastic_evals.multi_turn` (`MultiTurnExampleInput`,
`MultiTurnExampleOutput`, `Transcript`, ...).

**Targets.**

| Target                 | Use for                                                                                                                                                                                                                                       |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `AgentBuilderTarget`   | An Agent Builder agent. Each turn runs through `converse/async` with its own execution id and is never sent twice: a dropped connection or an "already exists" rejection follows the original turn, and a turn past its deadline is aborted. |
| `ModelConnectorTarget` | A model connector, through `KibanaInferenceClient`. Supports `mode="live"` (the agent's replies are the history) and `mode="fixed_history"` (each turn is answered against the reference replies, so per-turn expected answers stay valid).  |
| `CustomTarget`         | Any other system, such as an external agent: pass an async `send_turn(request, params, target_conversation_id)`.                                                                                                                              |

**User policies.** `scripted()` (the default) sends the example's messages in order.
`reactive(next_turn)` picks the next message from what the agent did; it never sees expected answers
or reference replies, and must return stable turn ids. Confirmations are approved automatically
(`prompts=PromptPolicy(auto_confirm=False)` turns that off), and a question from the agent is
answered with the next scripted message, which keeps its turn id.

**Hooks and deadlines.** `before_example` (with `seeding_data`), `before_conversation`, `before_turn`
(with the turn's `seeding_data.turns` entry) and `after_example` (always runs, with the transcript)
receive a `HookContext` with the run key; they may be sync or async. `max_turns`, `turn_timeout_s`
and `example_timeout_s` bound a run. A failure in setup, the agent call, choosing the next message or
`after_example` is recorded in `transcript.failure` (phase `setup`, `agent_call`, `next_message` or
`teardown`) with the turns that completed; the task never raises, evaluators still run and the
failure is stored with the results. Each turn runs in its own root span, so it has its own trace id.

**Scopes and score names.** Each evaluator grades at a scope:

| Scope          | Default for                                    | What it grades                                                                   |
| -------------- | ---------------------------------------------- | -------------------------------------------------------------------------------- |
| `final_turn`   | Judges                                         | The last reply, with that turn's expected answer (or `output["expected"]`)       |
| `summed`       | Latency, token and tool-call evaluators        | Every turn, added up into one score                                              |
| `conversation` | Conversation evaluators such as coherence      | The whole transcript once, with `output["expected"]`                             |
| `turn`         | Opt in with `with_scope`                       | Every turn (or `with_scope(e, "turn", turns=["q1"])`), combined by average       |

An evaluator declares its default with a `default_scope` attribute (`SimpleEvaluator(...,
default_scope="summed")`, `KibanaEvaluatorConfig(..., default_scope="summed")`). An evaluator at its
default scope keeps its name. Changing the scope, combining by the lowest (`combine="min"`) or
choosing turns gives a derived name, such as `groundedness (per turn)`, `groundedness (per turn,
lowest)` or `groundedness (turns q1 q3)`, so a changed run is never compared with a baseline graded
differently. Chosen turn ids are sorted, and long or unusual lists are shortened to a count and hash,
such as `groundedness (7 turns d8032a23)`. If a run fails before its final turn completes, final-turn
and conversation scores are unavailable; summed and per-turn scores still cover the turns that ran. Each `EvaluationRun` keeps one score per example, repetition and evaluator, with the
per-turn values in `turn_results`. The Kibana score store sends those to the turn-scores stream and
stores the transcript once per example and repetition; score documents of transcript runs omit
`task.output`.

Kibana-run evaluators from `kibana_evaluators()` grade the whole transcript in one `_evaluate` call
per transcript and scope, shared across the evaluators of the call, and Kibana applies the same rules.

**Isolating runs.** Every task and hook gets a run key (`execution_id`, `model`, `example_id`,
`repetition`). Map it to your own index name or memory scope so concurrent runs, models and
repetitions don't share state. A suite that can't isolate runs passes `concurrency=1` to
`run_experiment`.

A run fails its coverage check (`CoverageError`) when a multi-turn example produced no result or no
score; examples whose transcript records a failure are logged instead. Single-turn runs without a
score are only logged.

## Configuration

### Environment variables

| Variable                             | Description                                              | Required | Default                           |
| ------------------------------------ | -------------------------------------------------------- | -------- | --------------------------------- |
| `KIBANA_URL`                         | Kibana base URL                                          | No       | `http://localhost:5601`           |
| `KIBANA_API_KEY`                     | API key with `evals` plugin privilege for secured Kibana | No       | -                                 |
| `CONNECTOR_ID`                       | Kibana connector ID for tasks and LLM evaluators         | No       | -                                 |
| `EVALUATION_CONNECTOR_ID`            | Connector ID for evaluator LLMs                          | No       | -                                 |
| `ELASTICSEARCH_URL`                  | Elasticsearch URL for trace lookup                       | No       | -                                 |
| `ELASTICSEARCH_API_KEY`              | API key for Elasticsearch trace lookup                   | No       | -                                 |
| `ELASTIC_EVALS_RUN_ID`               | Override run ID                                          | No       | UUID                              |
| `ELASTIC_EVALS_REPETITIONS`          | Number of repetitions                                    | No       | `1`                               |
| `ELASTIC_EVALS_CONCURRENCY`          | Concurrency level                                        | No       | `5`                               |
| `ELASTIC_EVALS_LOG_LEVEL`            | Log level                                                | No       | `INFO`                            |
| `ELASTIC_EVALS_MODEL`                | JSON model metadata override                             | No       | -                                 |
| `ELASTIC_EVALS_TRACING_ENABLED`      | Enable tracing (`true`/`false`)                          | No       | `true`                            |
| `ELASTIC_OTLP_ENDPOINT`              | OTLP/HTTP base endpoint                                  | No       | `http://localhost:4318`           |
| `ELASTIC_OTLP_API_KEY`              | API key used for OTLP Authorization header               | No       | -                                 |
| `ELASTIC_EVALS_TRACING_SERVICE_NAME` | Tracing service name                                     | No       | `elastic-evals`                   |

Tracing is on by default and starts automatically on the first `run_experiment` call. If no
collector answers at `ELASTIC_OTLP_ENDPOINT`, the run fails before it starts; set
`ELASTIC_EVALS_TRACING_ENABLED=false` to run without traces. Kibana's trace-based evaluators
need tracing unless the task returns its own `_interaction_trace_id`.

The SDK logs under `elastic_evals` and installs no handler. Call `setup_logging()` for its
Rich console output; the CLI does. An app that configures logging gets SDK lines through its
own handlers.

Scores carry the git branch and commit of the working directory. When the system under test
is another checkout, pass its revision: `ElasticEvalsConfig(git=get_git_metadata("/path/to/kibana"))`.
In a Buildkite job they also carry the build, read from the `BUILDKITE_*` variables.

## Evaluators reference

### LLM evaluators

- **Correctness analysis**: structured judgment of factuality, relevance, and sequence accuracy
- **Groundedness analysis**: verifies claims against tool-call evidence
- **Criteria evaluator**: custom PASS/FAIL/N/A criteria for arbitrary checks

## Score ingestion

`elastic-evals` posts scores to `POST /internal/evals/scores` once per evaluator result.
The SDK no longer writes score documents directly to Elasticsearch.

## Datasets

`run_experiment()` syncs datasets to Kibana before each run by calling
`POST /internal/evals/datasets/_upsert`, then reads canonical examples from
`GET /internal/evals/datasets/{dataset_id}`.

**This sync is destructive**: examples missing from a later run's dataset payload are deleted
from Kibana dataset storage.

## Evaluators API

`KibanaEvaluatorsClient` exposes the four raw Kibana evaluator endpoints: list evaluators,
resolve trace instrumentation, validate evaluator evidence, and evaluate a trace. It returns
per-evaluator errors from a successful evaluation as typed result items rather than raising them.

The following manual smoke test requires an indexed trace and a Kibana connector. The API key
needs `read_evals` for listing and `manage_evals` for the other operations.

```python
import asyncio
import os

from elastic_evals.api import (
    EvaluateEvaluatorConfig,
    EvaluateRequest,
    EvaluationInstrumentation,
    EvaluationSubject,
    EvaluationTrace,
    KibanaEvaluatorsClient,
    ValidateEvaluatorConfig,
    ValidateEvaluatorsRequest,
)


async def main() -> None:
    trace_id = os.environ["TRACE_ID"]
    connector_id = os.environ["EVALUATION_CONNECTOR_ID"]
    client = KibanaEvaluatorsClient(
        os.environ.get("KIBANA_URL", "http://localhost:5601"),
        api_key=os.environ.get("KIBANA_API_KEY"),
    )

    available = await client.list_evaluators()
    names = {evaluator.name for evaluator in available.evaluators}
    expected_names = {
        "groundedness",
        "correctness",
        "latency",
        "input_tokens",
        "output_tokens",
        "tool_calls",
    }
    print("evaluators:", sorted(names))
    assert expected_names <= names

    resolved = await client.resolve_instrumentation(trace_id)
    if resolved.recommended_instrumentation is None:
        raise RuntimeError("No instrumentation profile found for this trace")
    profile = resolved.recommended_instrumentation.profile
    print("instrumentation:", profile)

    subject = EvaluationSubject(
        traces=[
            EvaluationTrace(
                trace_id=trace_id,
                reference_data={"expected": "The expected answer for this trace"},
            )
        ],
        instrumentation=EvaluationInstrumentation(profile=profile),
    )
    validation = await client.validate(
        ValidateEvaluatorsRequest(
            subject=subject,
            evaluators=[
                ValidateEvaluatorConfig(name="latency"),
                ValidateEvaluatorConfig(name="correctness"),
            ],
        )
    )
    for evaluator in validation.evaluators:
        print("validation:", evaluator.name, evaluator.ready, evaluator.unmet)

    evaluation = await client.evaluate(
        EvaluateRequest(
            subject=subject,
            evaluators=[
                EvaluateEvaluatorConfig(name="latency"),
                EvaluateEvaluatorConfig(name="correctness", connector_id=connector_id),
            ],
        )
    )
    for result in evaluation.results:
        if result.status == "ok":
            for score in result.scores or []:
                print("score:", result.evaluator.name, score.name, score.score, score.label)
        else:
            print("error:", result.evaluator.name, result.error)


asyncio.run(main())
```

Correctness returns three sub-scores: `factuality`, `relevance`, and `sequence_accuracy`.
The client retries transient failures, so an ambiguous `_evaluate` failure can repeat LLM
inference work and cost.

## CLI

```bash
elastic-evals run <script.py>        # Run evaluation script
elastic-evals run --suite <suite>    # Run a registered suite plugin
elastic-evals list                   # List suites and example scripts
```

### Suite discovery plugins

Suites are discovered via Python entry points:

```toml
[project.entry-points."elastic_evals.suites"]
my-suite = "my_package.my_suite:get_suite"
```

Entry points return an `EvaluationSuite` instance (sync or async):

```python
from elastic_evals.runner.suites import EvaluationSuite

def get_suite() -> EvaluationSuite:
    return EvaluationSuite(
        id="my-suite",
        description="My evaluation suite.",
        run=run_suite,
    )
```

### Built-in example: Agent Builder

The repo registers a suite plugin at `examples/agent_builder/suite_plugin.py`:

```toml
[project.entry-points."elastic_evals.suites"]
agent-builder = "examples.agent_builder.suite_plugin:get_suite"
```

Run it with:

```bash
elastic-evals run --suite agent-builder \
  --connector-id "<connector-id>" \
  --evaluation-connector-id "<evaluator-connector-id>" \
  --kibana-url "http://elastic:changeme@localhost:5620" \
  --tracing-endpoint "http://localhost:4320"
```

## Examples

- [Agent Builder](examples/agent_builder/) - Evaluate Agent Builder responses
- [Chatbot RAG App](examples/chatbot_rag_app/) - Evaluate the Dockerized chatbot-rag-app with criteria and source-citation scoring

## Development

Install dev dependencies and set up pre-commit hooks for automatic linting and formatting:

```bash
uv sync
uv run pre-commit install
```

Pre-commit runs [ruff](https://docs.astral.sh/ruff/) for linting and formatting on every commit. You can also run them manually:

```bash
uv run ruff check src/       # lint
uv run ruff format src/      # format
uv run pre-commit run --all-files  # run all hooks
```

## License

Elastic License 2.0
