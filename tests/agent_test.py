from __future__ import annotations

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from src.agent import (
    INVALID_SPAWN_ARGS_RESULT,
    MAX_TURNS_MESSAGE,
    MAX_TURNS_SUMMARY_PROMPT,
    TOOL_DENIED_RESULT,
    TOOL_INTERRUPTED_RESULT,
    TOOL_NO_RESULT,
    Agent,
)
from src.events import (
    Event,
    InvalidContentSchema,
    MessageDisplay,
    PermissionRequest,
    PostToolUse,
    PreToolUse,
    Stop,
    SubagentStart,
    SubagentStop,
    SubagentTask,
    ThinkingDisplay,
)
from src.prompts import SYSTEM_PROMPT
from src.provider import PROVIDER_CONFIGS, Provider, ProviderResponse, StreamChunk, ToolCall
from src.tools.spawn_agent import SCHEMA as SPAWN_AGENT_SCHEMA


class AnswerSchema(BaseModel):
    answer: str


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent local .env or host environment variables from leaking into tests."""
    monkeypatch.setattr("src.provider.load_dotenv", lambda *_args, **_kwargs: False)
    for config in PROVIDER_CONFIGS.values():
        monkeypatch.delenv(config.env_var, raising=False)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)


async def async_iter(items: list[Any]) -> AsyncIterator[Any]:
    for item in items:
        yield item


def make_mock_provider(turns: list[list[StreamChunk]]) -> MagicMock:
    """Create a mock Provider whose stream() yields the given chunks per turn."""
    provider = MagicMock(spec=Provider)
    turn_iter = iter(turns)
    provider.stream.side_effect = lambda **_kwargs: async_iter(next(turn_iter))
    return provider


def make_complete_provider(responses: list[ProviderResponse]) -> MagicMock:
    """Create a mock Provider whose complete() returns the given responses per turn."""
    provider = MagicMock(spec=Provider)
    provider.complete.side_effect = list(responses)
    return provider


def make_litellm_chunk(
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str | None = None,
) -> SimpleNamespace:
    delta = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        tool_calls=tool_calls,
    )
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)])


async def drive_agent(
    agent: Agent,
    user_input: str,
    *,
    permission_responses: dict[str, list[Any] | None] | None = None,
    tool_results: dict[str, str] | None = None,
    effort: str = "medium",
    stream: bool = True,
) -> list[Event]:
    """Drive Agent.run() to completion, answering PermissionRequest, PreToolUse and
    SubagentStart.

    The caller answers PermissionRequest with a list ([True] approves), PreToolUse with
    [result], like EventHandler.process does, and SubagentStart with {id: result}. Effort is required by Agent.run()
    and defaults to "medium" here since the agent has no effort of its own.
    """
    events: list[Event] = []
    gen = agent.run(user_input, effort=effort, stream=stream)
    pending_send: Any = None

    while True:
        try:
            event = await gen.asend(pending_send)  # type: ignore[arg-type]
        except StopAsyncIteration:
            break
        events.append(event)
        pending_send = None

        if isinstance(event, PermissionRequest):
            pending_send = (permission_responses or {}).get(event.id, [True])
        elif isinstance(event, PreToolUse):
            # The caller runs the tool and answers with [result].
            pending_send = [(tool_results or {}).get(event.id, "ok")]
        elif isinstance(event, SubagentStart):
            # The caller runs the sub-agents and answers with {id: result}.
            pending_send = {
                subagent.id: (tool_results or {}).get(subagent.id, "ok")
                for subagent in event.subagents
            }

    return events


# ---------------------------------------------------------------------------
# Agent.__init__
# ---------------------------------------------------------------------------


def test_init_sets_defaults_and_system_history() -> None:
    provider = make_mock_provider([])
    agent = Agent(provider=provider)

    assert agent.provider is provider
    assert agent.system_prompt.startswith(SYSTEM_PROMPT)
    assert agent.tools == []
    assert agent.max_turns == 20
    assert agent.output_schema is None
    assert agent.history == [{"role": "system", "content": agent.system_prompt}]


def test_init_accepts_custom_tools_and_max_turns() -> None:
    provider = make_mock_provider([])
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    agent = Agent(provider=provider, tools=tools, max_turns=5)

    assert agent.tools == tools
    assert agent.max_turns == 5


@pytest.mark.parametrize("max_turns", [0, -1, -10])
def test_init_rejects_non_positive_max_turns(max_turns: int) -> None:
    provider = make_mock_provider([])
    with pytest.raises(ValueError, match="max_turns must be at least 1"):
        Agent(provider=provider, max_turns=max_turns)


# ---------------------------------------------------------------------------
# Agent.run — streaming, thinking, messages, history
# ---------------------------------------------------------------------------


async def test_run_streams_thinking_and_message_events_and_stops() -> None:
    chunks = [
        StreamChunk(reasoning="pondering..."),
        StreamChunk(content='{"answer": '),
        StreamChunk(content='"42"}', finish_reason="stop"),
    ]
    provider = make_mock_provider([chunks])
    agent = Agent(provider=provider)

    events = await drive_agent(agent, "What is the answer?")

    assert events == [
        ThinkingDisplay(text="pondering..."),
        MessageDisplay(text='{"answer": '),
        MessageDisplay(text='"42"}'),
        Stop(text='{"answer": "42"}'),
    ]
    assert agent.history == [
        {"role": "system", "content": agent.system_prompt},
        {"role": "user", "content": "What is the answer?"},
        {"role": "assistant", "content": '{"answer": "42"}'},
    ]
    provider.stream.assert_called_once()
    call_kwargs = provider.stream.call_args.kwargs
    assert call_kwargs["tools"] == []
    assert call_kwargs["output_schema"] is None
    assert call_kwargs["reasoning_effort"] == "medium"


@pytest.mark.parametrize("effort", [None, "", "LOW", "High", "max", "none"])
async def test_run_rejects_missing_or_invalid_effort(effort: str | None) -> None:
    provider = make_mock_provider([])
    agent = Agent(provider=provider)
    gen = agent.run("hi", effort=effort)

    with pytest.raises(ValueError, match="effort must be one of"):
        await gen.asend(None)

    # Validation happens before the user message is recorded or the model is called.
    assert agent.history == [{"role": "system", "content": agent.system_prompt}]
    provider.stream.assert_not_called()
    provider.complete.assert_not_called()


async def test_run_allows_plain_text_when_output_schema_is_none() -> None:
    provider = make_mock_provider([[StreamChunk(content="plain text", finish_reason="stop")]])
    agent = Agent(provider=provider)

    events = await drive_agent(agent, "hi")

    assert events == [
        MessageDisplay(text="plain text"),
        Stop(text="plain text"),
    ]


async def test_run_validates_dict_output_schema_success_and_failure() -> None:
    schema: dict[str, Any] = {"type": "object", "properties": {"answer": {"type": "string"}}}

    valid_provider = make_mock_provider(
        [[StreamChunk(content='{"answer": "yes"}', finish_reason="stop")]]
    )
    agent = Agent(provider=valid_provider)
    agent.output_schema = schema

    valid_events = await drive_agent(agent, "question")
    assert valid_events == [
        MessageDisplay(text='{"answer": "yes"}'),
        Stop(text='{"answer": "yes"}'),
    ]

    invalid_provider = make_mock_provider([[StreamChunk(content="not json", finish_reason="stop")]])
    agent_invalid = Agent(provider=invalid_provider)
    agent_invalid.output_schema = schema

    invalid_events = await drive_agent(agent_invalid, "question")
    assert invalid_events == [
        MessageDisplay(text="not json"),
        InvalidContentSchema(text="Invalid JSON content"),
        Stop(text="not json"),
    ]


async def test_run_validates_basemodel_output_schema_success_and_failure() -> None:
    valid_provider = make_mock_provider(
        [[StreamChunk(content='{"answer": "yes"}', finish_reason="stop")]]
    )
    agent = Agent(provider=valid_provider)
    agent.output_schema = AnswerSchema

    valid_events = await drive_agent(agent, "question")
    assert valid_events == [
        MessageDisplay(text='{"answer": "yes"}'),
        Stop(text='{"answer": "yes"}'),
    ]

    invalid_provider = make_mock_provider(
        [[StreamChunk(content='{"wrong_field": 123}', finish_reason="stop")]]
    )
    agent_invalid = Agent(provider=invalid_provider)
    agent_invalid.output_schema = AnswerSchema

    invalid_events = await drive_agent(agent_invalid, "question")
    assert invalid_events == [
        MessageDisplay(text='{"wrong_field": 123}'),
        InvalidContentSchema(text="Invalid JSON content"),
        Stop(text='{"wrong_field": 123}'),
    ]


# ---------------------------------------------------------------------------
# Agent.run — non-streaming mode
# ---------------------------------------------------------------------------


async def test_run_non_streaming_calls_complete_once_and_emits_one_message() -> None:
    provider = make_complete_provider([ProviderResponse(content="plain text", model="m")])
    agent = Agent(provider=provider)

    events = await drive_agent(agent, "hi", stream=False)

    assert events == [
        MessageDisplay(text="plain text"),
        Stop(text="plain text"),
    ]
    provider.complete.assert_awaited_once()
    provider.stream.assert_not_called()
    call_kwargs = provider.complete.call_args.kwargs
    assert call_kwargs["tools"] == []
    assert call_kwargs["output_schema"] is None
    assert call_kwargs["reasoning_effort"] == "medium"
    assert agent.history == [
        {"role": "system", "content": agent.system_prompt},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "plain text"},
    ]


async def test_run_non_streaming_handles_tool_calls_and_permissions() -> None:
    tool_call = ToolCall(id="call_1", name="read_file", arguments={"path": "README.md"})
    provider = make_complete_provider(
        [
            ProviderResponse(content="", model="m", tool_calls=[tool_call]),
            ProviderResponse(content="done", model="m"),
        ]
    )
    agent = Agent(provider=provider)

    events = await drive_agent(
        agent,
        "Read",
        stream=False,
        tool_results={"call_1": "file contents"},
    )

    assert events == [
        PermissionRequest(id="call_1", tool_name="read_file", args={"path": "README.md"}),
        PreToolUse(id="call_1", tool_name="read_file", args={"path": "README.md"}),
        PostToolUse(id="call_1", tool_name="read_file", result="file contents"),
        MessageDisplay(text="done"),
        Stop(text="done"),
    ]
    assert provider.complete.await_count == 2
    provider.stream.assert_not_called()
    assert {"role": "tool", "tool_call_id": "call_1", "content": "file contents"} in (agent.history)


async def test_run_non_streaming_emits_no_message_for_empty_content() -> None:
    provider = make_complete_provider([ProviderResponse(content="", model="m")])
    agent = Agent(provider=provider)

    events = await drive_agent(agent, "hi", stream=False)

    assert events == [Stop(text="")]


# ---------------------------------------------------------------------------
# Agent.run — regular tool calls & permissions
# ---------------------------------------------------------------------------


async def test_run_executes_tool_call_and_continues_next_turn() -> None:
    tool_call = ToolCall(id="call_1", name="read_file", arguments={"path": "README.md"})
    turns = [
        [StreamChunk(content="", tool_calls=[tool_call], finish_reason="tool_calls")],
        [StreamChunk(content='{"done": true}', finish_reason="stop")],
    ]
    provider = make_mock_provider(turns)
    agent = Agent(provider=provider)

    events = await drive_agent(
        agent,
        "Read README",
        tool_results={"call_1": "file contents"},
    )

    assert events == [
        PermissionRequest(id="call_1", tool_name="read_file", args={"path": "README.md"}),
        PreToolUse(id="call_1", tool_name="read_file", args={"path": "README.md"}),
        PostToolUse(id="call_1", tool_name="read_file", result="file contents"),
        MessageDisplay(text='{"done": true}'),
        Stop(text='{"done": true}'),
    ]
    assert agent.history == [
        {"role": "system", "content": agent.system_prompt},
        {"role": "user", "content": "Read README"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": json.dumps({"path": "README.md"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "file contents"},
        {"role": "assistant", "content": '{"done": true}'},
    ]


async def test_run_permission_approved_and_denied() -> None:
    call_approved = ToolCall(id="c1", name="write_file", arguments={"path": "a.txt"})
    call_denied = ToolCall(id="c2", name="run_bash", arguments={"command": "rm -rf /"})
    turns = [
        [
            StreamChunk(
                content='{"step": 1}',
                tool_calls=[call_approved, call_denied],
                finish_reason="tool_calls",
            )
        ],
        [StreamChunk(content='{"done": true}', finish_reason="stop")],
    ]
    provider = make_mock_provider(turns)
    agent = Agent(provider=provider)

    events = await drive_agent(
        agent,
        "Do both",
        permission_responses={"c1": [True], "c2": [False]},
        tool_results={"c1": "written"},
    )

    assert events == [
        MessageDisplay(text='{"step": 1}'),
        PermissionRequest(id="c1", tool_name="write_file", args={"path": "a.txt"}),
        PreToolUse(id="c1", tool_name="write_file", args={"path": "a.txt"}),
        PostToolUse(id="c1", tool_name="write_file", result="written"),
        PermissionRequest(id="c2", tool_name="run_bash", args={"command": "rm -rf /"}),
        PostToolUse(id="c2", tool_name="run_bash", result="Tool call denied by user"),
        MessageDisplay(text='{"done": true}'),
        Stop(text='{"done": true}'),
    ]
    tool_messages = [m for m in agent.history if m["role"] == "tool"]
    assert tool_messages == [
        {"role": "tool", "tool_call_id": "c1", "content": "written"},
        {"role": "tool", "tool_call_id": "c2", "content": "Tool call denied by user"},
    ]


async def test_run_always_yields_permission_request_before_pre_tool_use() -> None:
    tool_call = ToolCall(id="c1", name="read_file", arguments={"path": "x.py"})
    turns = [
        [StreamChunk(content='{"ok": 1}', tool_calls=[tool_call], finish_reason="tool_calls")],
        [StreamChunk(content='{"ok": 2}', finish_reason="stop")],
    ]
    provider = make_mock_provider(turns)
    agent = Agent(provider=provider)

    events = await drive_agent(agent, "Read", tool_results={"c1": "data"})

    permission_index = events.index(
        PermissionRequest(id="c1", tool_name="read_file", args={"path": "x.py"})
    )
    assert events[permission_index + 1] == PreToolUse(
        id="c1", tool_name="read_file", args={"path": "x.py"}
    )


async def test_run_denies_tool_when_permission_answer_is_none() -> None:
    tool_call = ToolCall(id="c1", name="write_file", arguments={"path": "a.txt"})
    turns = [
        [StreamChunk(content="", tool_calls=[tool_call], finish_reason="tool_calls")],
        [StreamChunk(content='{"done": true}', finish_reason="stop")],
    ]
    provider = make_mock_provider(turns)
    agent = Agent(provider=provider)

    events = await drive_agent(agent, "Write", permission_responses={"c1": None})

    assert not any(isinstance(e, PreToolUse) for e in events)
    assert PostToolUse(id="c1", tool_name="write_file", result="Tool call denied by user") in events


# ---------------------------------------------------------------------------
# Agent.run — max_turns limit
# ---------------------------------------------------------------------------


async def test_run_asks_for_a_summary_without_tools_at_max_turns() -> None:
    tool_call_1 = ToolCall(id="c1", name="read_file", arguments={"path": "1.txt"})
    tool_call_2 = ToolCall(id="c2", name="read_file", arguments={"path": "2.txt"})
    turns = [
        [StreamChunk(content="", tool_calls=[tool_call_1], finish_reason="tool_calls")],
        [StreamChunk(content="", tool_calls=[tool_call_2], finish_reason="tool_calls")],
        [StreamChunk(content="Read both files.", finish_reason="stop")],
    ]
    provider = make_mock_provider(turns)
    agent = Agent(provider=provider, max_turns=2)

    events = await drive_agent(agent, "Loop", tool_results={"c1": "r1", "c2": "r2"})

    assert events[-2:] == [MessageDisplay(text="Read both files."), Stop(text="Read both files.")]
    assert provider.stream.call_count == 3
    # Only the final summary call disables tools.
    assert "tool_choice" not in provider.stream.call_args_list[1].kwargs
    assert provider.stream.call_args_list[2].kwargs["tool_choice"] == "none"
    # The model saw the last tool result, then the summary request.
    assert agent.history[-3:] == [
        {"role": "tool", "tool_call_id": "c2", "content": "r2"},
        {"role": "user", "content": MAX_TURNS_SUMMARY_PROMPT.format(max_turns=2)},
        {"role": "assistant", "content": "Read both files."},
    ]


async def test_run_ignores_tool_calls_in_the_max_turns_summary() -> None:
    tool_call = ToolCall(id="c1", name="read_file", arguments={"path": "1.txt"})
    extra_call = ToolCall(id="c2", name="read_file", arguments={"path": "2.txt"})
    turns = [
        [StreamChunk(tool_calls=[tool_call], finish_reason="tool_calls")],
        [StreamChunk(content="summary", tool_calls=[extra_call], finish_reason="tool_calls")],
    ]
    agent = Agent(provider=make_mock_provider(turns), max_turns=1)

    events = await drive_agent(agent, "Loop")

    assert events[-1] == Stop(text="summary")
    assert not any(isinstance(e, PermissionRequest) and e.id == "c2" for e in events)
    assert agent.history[-1] == {"role": "assistant", "content": "summary"}


async def test_run_falls_back_to_max_turns_message_when_summary_is_empty() -> None:
    tool_call = ToolCall(id="c1", name="read_file", arguments={"path": "1.txt"})
    turns = [
        [StreamChunk(tool_calls=[tool_call], finish_reason="tool_calls")],
        [StreamChunk(content="", finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns), max_turns=1)

    events = await drive_agent(agent, "Loop")

    assert events[-1] == Stop(text=MAX_TURNS_MESSAGE.format(max_turns=1))


async def test_run_non_streaming_summary_at_max_turns() -> None:
    tool_call = ToolCall(id="c1", name="read_file", arguments={"path": "1.txt"})
    provider = make_complete_provider(
        [
            ProviderResponse(content="", model="m", tool_calls=[tool_call]),
            ProviderResponse(content="summary", model="m"),
        ]
    )
    agent = Agent(provider=provider, max_turns=1)

    events = await drive_agent(agent, "Loop", stream=False)

    assert events[-2:] == [MessageDisplay(text="summary"), Stop(text="summary")]
    assert provider.complete.call_args_list[1].kwargs["tool_choice"] == "none"


# ---------------------------------------------------------------------------
# Agent.run — missing tool answers and interrupted runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("answer", [None, []])
async def test_run_reports_missing_tool_result_instead_of_crashing(answer: Any) -> None:
    tool_call = ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})
    turns = [
        [StreamChunk(tool_calls=[tool_call], finish_reason="tool_calls")],
        [StreamChunk(content="done", finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns))
    gen = agent.run("Read", effort="medium")

    assert isinstance(await gen.asend(None), PermissionRequest)
    assert isinstance(await gen.asend([True]), PreToolUse)
    assert await gen.asend(answer) == PostToolUse(
        id="c1", tool_name="read_file", result=TOOL_NO_RESULT
    )
    events = [event async for event in gen]

    assert events[-1] == Stop(text="done")
    assert {"role": "tool", "tool_call_id": "c1", "content": TOOL_NO_RESULT} in agent.history


async def test_run_converts_tool_results_to_strings() -> None:
    tool_call = ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})
    turns = [
        [StreamChunk(tool_calls=[tool_call], finish_reason="tool_calls")],
        [StreamChunk(content="done", finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns))
    gen = agent.run("Read", effort="medium")

    await gen.asend(None)
    await gen.asend([True])
    assert await gen.asend([42]) == PostToolUse(id="c1", tool_name="read_file", result="42")
    await gen.aclose()


def _two_call_agent() -> Agent:
    calls = [
        ToolCall(id="c1", name="read_file", arguments={"path": "a.py"}),
        ToolCall(id="c2", name="read_file", arguments={"path": "b.py"}),
    ]
    return Agent(
        provider=make_mock_provider([[StreamChunk(tool_calls=calls, finish_reason="tool_calls")]])
    )


def _tool_messages(agent: Agent) -> list[dict[str, Any]]:
    return [m for m in agent.history if m["role"] == "tool"]


async def test_run_closed_before_any_result_fills_every_tool_result() -> None:
    agent = _two_call_agent()
    gen = agent.run("Read", effort="medium")

    await gen.asend(None)  # PermissionRequest c1
    await gen.asend([True])  # PreToolUse c1
    await gen.aclose()

    assert _tool_messages(agent) == [
        {"role": "tool", "tool_call_id": "c1", "content": TOOL_INTERRUPTED_RESULT},
        {"role": "tool", "tool_call_id": "c2", "content": TOOL_INTERRUPTED_RESULT},
    ]


async def test_run_closed_after_first_result_fills_the_remaining_ones() -> None:
    agent = _two_call_agent()
    gen = agent.run("Read", effort="medium")

    await gen.asend(None)
    await gen.asend([True])
    assert isinstance(await gen.asend(["a"]), PostToolUse)
    await gen.aclose()

    assert _tool_messages(agent) == [
        {"role": "tool", "tool_call_id": "c1", "content": "a"},
        {"role": "tool", "tool_call_id": "c2", "content": TOOL_INTERRUPTED_RESULT},
    ]


async def test_run_exception_thrown_by_caller_fills_tool_results() -> None:
    agent = _two_call_agent()
    gen = agent.run("Read", effort="medium")

    await gen.asend(None)
    with pytest.raises(RuntimeError, match="boom"):
        await gen.athrow(RuntimeError("boom"))

    assert [m["content"] for m in _tool_messages(agent)] == [TOOL_INTERRUPTED_RESULT] * 2


# ---------------------------------------------------------------------------
# Agent.run — output schema checked on the final answer only
# ---------------------------------------------------------------------------


def test_init_accepts_output_schema() -> None:
    agent = Agent(provider=make_mock_provider([]), output_schema=AnswerSchema)

    assert agent.output_schema is AnswerSchema


async def test_run_does_not_validate_output_schema_on_tool_call_turns() -> None:
    tool_call = ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})
    turns = [
        [StreamChunk(content="", tool_calls=[tool_call], finish_reason="tool_calls")],
        [StreamChunk(content='{"answer": "yes"}', finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns), output_schema=AnswerSchema)

    events = await drive_agent(agent, "question")

    assert not any(isinstance(e, InvalidContentSchema) for e in events)
    assert events[-1] == Stop(text='{"answer": "yes"}')


async def test_run_reports_invalid_final_answer_once_after_tool_calls() -> None:
    tool_call = ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})
    turns = [
        [StreamChunk(content="", tool_calls=[tool_call], finish_reason="tool_calls")],
        [StreamChunk(content="not json", finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns), output_schema={"type": "object"})

    events = await drive_agent(agent, "question")

    assert [e for e in events if isinstance(e, InvalidContentSchema)] == [
        InvalidContentSchema(text="Invalid JSON content")
    ]
    assert events[-2:] == [InvalidContentSchema(text="Invalid JSON content"), Stop(text="not json")]


# ---------------------------------------------------------------------------
# Agent.run — spawn_agent tool calls (the caller runs the sub-agent)
# ---------------------------------------------------------------------------


async def test_run_spawn_asks_permission_then_takes_the_callers_result() -> None:
    spawn = ToolCall(id="s1", name="spawn_agent", arguments={"task": "Inspect", "effort": "high"})
    turns = [
        [StreamChunk(tool_calls=[spawn], finish_reason="tool_calls")],
        [StreamChunk(content="finished", finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns), tools=[SPAWN_AGENT_SCHEMA])

    events = await drive_agent(agent, "delegate", tool_results={"s1": "child report"})

    assert events == [
        PermissionRequest(
            id="s1", tool_name="spawn_agent", args={"task": "Inspect", "effort": "high"}
        ),
        SubagentStart(subagents=(SubagentTask(id="s1", task="Inspect", effort="high"),)),
        SubagentStop(id="s1", task="Inspect", result="child report"),
        MessageDisplay(text="finished"),
        Stop(text="finished"),
    ]
    assert _tool_messages(agent) == [
        {"role": "tool", "tool_call_id": "s1", "content": "child report"}
    ]


async def test_run_spawn_defaults_effort_to_medium() -> None:
    spawn = ToolCall(id="s1", name="spawn_agent", arguments={"task": "Inspect"})
    turns = [
        [StreamChunk(tool_calls=[spawn], finish_reason="tool_calls")],
        [StreamChunk(content="finished", finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns))

    events = await drive_agent(agent, "delegate")

    assert (
        SubagentStart(subagents=(SubagentTask(id="s1", task="Inspect", effort="medium"),)) in events
    )


async def test_run_denied_spawn_emits_subagent_stop_without_start() -> None:
    spawn = ToolCall(id="s1", name="spawn_agent", arguments={"task": "Inspect"})
    turns = [
        [StreamChunk(tool_calls=[spawn], finish_reason="tool_calls")],
        [StreamChunk(content="ok", finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns))

    events = await drive_agent(agent, "delegate", permission_responses={"s1": [False]})

    assert not any(isinstance(e, SubagentStart) for e in events)
    assert SubagentStop(id="s1", task="Inspect", result=TOOL_DENIED_RESULT) in events
    assert _tool_messages(agent) == [
        {"role": "tool", "tool_call_id": "s1", "content": TOOL_DENIED_RESULT}
    ]


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"task": "   "},
        {"task": 3},
        {"task": "Inspect", "effort": "max"},
        {"task": "Inspect", "unexpected": True},
    ],
)
async def test_run_invalid_spawn_arguments_are_reported_without_permission(
    arguments: dict[str, Any],
) -> None:
    spawn = ToolCall(id="s1", name="spawn_agent", arguments=arguments)
    turns = [
        [StreamChunk(tool_calls=[spawn], finish_reason="tool_calls")],
        [StreamChunk(content="ok", finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns))

    events = await drive_agent(agent, "delegate")

    assert len(events) == 3
    post = events[0]
    assert isinstance(post, PostToolUse)
    assert post.tool_name == "spawn_agent"
    assert post.result.startswith(INVALID_SPAWN_ARGS_RESULT.format(error=""))
    assert events[1:] == [MessageDisplay(text="ok"), Stop(text="ok")]
    assert _tool_messages(agent) == [{"role": "tool", "tool_call_id": "s1", "content": post.result}]


async def test_run_handles_regular_and_spawn_calls_in_one_turn() -> None:
    regular = ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})
    spawn = ToolCall(id="s1", name="spawn_agent", arguments={"task": "Inspect"})
    provider = make_complete_provider(
        [
            ProviderResponse(content="", model="m", tool_calls=[regular, spawn]),
            ProviderResponse(content="final", model="m"),
        ]
    )
    agent = Agent(provider=provider)

    events = await drive_agent(
        agent, "do both", stream=False, tool_results={"c1": "data", "s1": "report"}
    )

    assert events == [
        PermissionRequest(id="c1", tool_name="read_file", args={"path": "a.py"}),
        PreToolUse(id="c1", tool_name="read_file", args={"path": "a.py"}),
        PostToolUse(id="c1", tool_name="read_file", result="data"),
        PermissionRequest(id="s1", tool_name="spawn_agent", args={"task": "Inspect"}),
        SubagentStart(subagents=(SubagentTask(id="s1", task="Inspect", effort="medium"),)),
        SubagentStop(id="s1", task="Inspect", result="report"),
        MessageDisplay(text="final"),
        Stop(text="final"),
    ]
    assert _tool_messages(agent) == [
        {"role": "tool", "tool_call_id": "c1", "content": "data"},
        {"role": "tool", "tool_call_id": "s1", "content": "report"},
    ]


# ---------------------------------------------------------------------------
# Agent.run — additional streaming / non-streaming coverage
# ---------------------------------------------------------------------------


async def test_run_accumulates_tool_calls_across_stream_chunks() -> None:
    call_1 = ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})
    call_2 = ToolCall(id="c2", name="read_file", arguments={"path": "b.py"})
    turns = [
        [
            StreamChunk(tool_calls=[call_1]),
            StreamChunk(tool_calls=[call_2], finish_reason="tool_calls"),
        ],
        [StreamChunk(content="done", finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns))

    events = await drive_agent(agent, "read both", tool_results={"c1": "a", "c2": "b"})

    assert events == [
        PermissionRequest(id="c1", tool_name="read_file", args={"path": "a.py"}),
        PreToolUse(id="c1", tool_name="read_file", args={"path": "a.py"}),
        PostToolUse(id="c1", tool_name="read_file", result="a"),
        PermissionRequest(id="c2", tool_name="read_file", args={"path": "b.py"}),
        PreToolUse(id="c2", tool_name="read_file", args={"path": "b.py"}),
        PostToolUse(id="c2", tool_name="read_file", result="b"),
        MessageDisplay(text="done"),
        Stop(text="done"),
    ]


async def test_run_non_streaming_validates_output_schema() -> None:
    # The mocked provider returns the payload untouched, so this exercises the
    # agent-level validation branch of the non-streaming path.
    provider = make_complete_provider([ProviderResponse(content="not json", model="m")])
    agent = Agent(provider=provider)
    agent.output_schema = AnswerSchema

    events = await drive_agent(agent, "hi", stream=False)

    assert events == [
        MessageDisplay(text="not json"),
        InvalidContentSchema(text="Invalid JSON content"),
        Stop(text="not json"),
    ]


async def test_run_with_real_provider_and_mocked_litellm() -> None:
    provider = Provider(api_key="sk-proj-test")
    agent = Agent(provider=provider)
    agent.output_schema = AnswerSchema

    stream_chunks = [
        make_litellm_chunk(reasoning_content="thinking"),
        make_litellm_chunk(content='{"answer": '),
        make_litellm_chunk(content='"hello"}', finish_reason="stop"),
    ]

    with patch("src.provider.acompletion", return_value=async_iter(stream_chunks)) as mock_acomp:
        events = await drive_agent(agent, "Say hello")

    mock_acomp.assert_awaited_once()
    assert mock_acomp.call_args.kwargs["reasoning_effort"] == "medium"
    assert events == [
        ThinkingDisplay(text="thinking"),
        MessageDisplay(text='{"answer": '),
        MessageDisplay(text='"hello"}'),
        Stop(text='{"answer": "hello"}'),
    ]


async def test_run_non_streaming_with_real_provider_and_mocked_litellm() -> None:
    provider = Provider(api_key="sk-proj-test")
    agent = Agent(provider=provider)

    message = SimpleNamespace(
        content="hello",
        tool_calls=None,
        model_dump=lambda: {"role": "assistant", "content": "hello"},
    )
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        model="gpt-4o-mini",
        usage=None,
    )

    with patch("src.provider.acompletion", return_value=response) as mock_acomp:
        events = await drive_agent(agent, "Say hello", effort="high", stream=False)

    mock_acomp.assert_awaited_once()
    assert mock_acomp.call_args.kwargs["stream"] is False
    assert mock_acomp.call_args.kwargs["reasoning_effort"] == "high"
    assert events == [MessageDisplay(text="hello"), Stop(text="hello")]


# ---------------------------------------------------------------------------
# Agent.run — several sub-agents in one turn (run in parallel by the caller)
# ---------------------------------------------------------------------------


def _spawn(call_id: str, task: str, **extra: Any) -> ToolCall:
    return ToolCall(id=call_id, name="spawn_agent", arguments={"task": task, **extra})


async def test_run_batches_every_approved_spawn_into_one_subagent_start() -> None:
    calls = [_spawn("s1", "Inspect a"), _spawn("s2", "Inspect b", effort="low")]
    turns = [
        [StreamChunk(tool_calls=calls, finish_reason="tool_calls")],
        [StreamChunk(content="done", finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns))

    events = await drive_agent(agent, "delegate", tool_results={"s1": "report a", "s2": "report b"})

    assert events == [
        PermissionRequest(id="s1", tool_name="spawn_agent", args={"task": "Inspect a"}),
        PermissionRequest(
            id="s2", tool_name="spawn_agent", args={"task": "Inspect b", "effort": "low"}
        ),
        SubagentStart(
            subagents=(
                SubagentTask(id="s1", task="Inspect a", effort="medium"),
                SubagentTask(id="s2", task="Inspect b", effort="low"),
            )
        ),
        SubagentStop(id="s1", task="Inspect a", result="report a"),
        SubagentStop(id="s2", task="Inspect b", result="report b"),
        MessageDisplay(text="done"),
        Stop(text="done"),
    ]
    assert _tool_messages(agent) == [
        {"role": "tool", "tool_call_id": "s1", "content": "report a"},
        {"role": "tool", "tool_call_id": "s2", "content": "report b"},
    ]


async def test_run_runs_regular_tools_before_sub_agents_but_keeps_call_order() -> None:
    calls = [
        _spawn("s1", "Inspect"),
        ToolCall(id="c1", name="read_file", arguments={"path": "a.py"}),
    ]
    turns = [
        [StreamChunk(tool_calls=calls, finish_reason="tool_calls")],
        [StreamChunk(content="done", finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns))

    events = await drive_agent(agent, "both", tool_results={"s1": "report", "c1": "data"})

    kinds = [type(e).__name__ for e in events]
    assert kinds == [
        "PermissionRequest",  # s1
        "PermissionRequest",  # c1
        "PreToolUse",  # c1 runs first
        "PostToolUse",
        "SubagentStart",  # then the sub-agent
        "SubagentStop",
        "MessageDisplay",
        "Stop",
    ]
    # The history keeps the order in which the model made the calls.
    assert _tool_messages(agent) == [
        {"role": "tool", "tool_call_id": "s1", "content": "report"},
        {"role": "tool", "tool_call_id": "c1", "content": "data"},
    ]


async def test_run_only_starts_approved_spawns_and_stops_every_valid_one() -> None:
    calls = [_spawn("s1", "Allowed"), _spawn("s2", "Denied"), _spawn("s3", "")]
    turns = [
        [StreamChunk(tool_calls=calls, finish_reason="tool_calls")],
        [StreamChunk(content="done", finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns))

    events = await drive_agent(
        agent, "delegate", permission_responses={"s2": [False]}, tool_results={"s1": "ok1"}
    )

    starts = [e for e in events if isinstance(e, SubagentStart)]
    assert starts == [SubagentStart(subagents=(SubagentTask(id="s1", task="Allowed"),))]
    # The invalid spawn never asks permission and is reported as a PostToolUse.
    assert [e.id for e in events if isinstance(e, PermissionRequest)] == ["s1", "s2"]
    assert [(e.id, e.result) for e in events if isinstance(e, SubagentStop)] == [
        ("s1", "ok1"),
        ("s2", TOOL_DENIED_RESULT),
    ]
    contents = {m["tool_call_id"]: m["content"] for m in _tool_messages(agent)}
    assert contents["s1"] == "ok1"
    assert contents["s2"] == TOOL_DENIED_RESULT
    assert contents["s3"].startswith(INVALID_SPAWN_ARGS_RESULT.format(error=""))


async def test_run_without_approved_spawns_yields_no_subagent_start() -> None:
    turns = [
        [StreamChunk(tool_calls=[_spawn("s1", "Denied")], finish_reason="tool_calls")],
        [StreamChunk(content="done", finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns))

    events = await drive_agent(agent, "delegate", permission_responses={"s1": None})

    assert not any(isinstance(e, SubagentStart) for e in events)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ({"s1": "report a"}, ["report a", TOOL_NO_RESULT]),  # s2 missing
        ({"s1": None, "s2": 7}, [TOOL_NO_RESULT, "7"]),
        (None, [TOOL_NO_RESULT, TOOL_NO_RESULT]),
        (["report a", "report b"], [TOOL_NO_RESULT, TOOL_NO_RESULT]),  # not a mapping
    ],
)
async def test_run_reports_missing_sub_agent_results(answer: Any, expected: list[str]) -> None:
    calls = [_spawn("s1", "a"), _spawn("s2", "b")]
    turns = [
        [StreamChunk(tool_calls=calls, finish_reason="tool_calls")],
        [StreamChunk(content="done", finish_reason="stop")],
    ]
    agent = Agent(provider=make_mock_provider(turns))
    gen = agent.run("delegate", effort="medium")

    await gen.asend(None)  # PermissionRequest s1
    await gen.asend([True])  # PermissionRequest s2
    assert isinstance(await gen.asend([True]), SubagentStart)
    stops = [await gen.asend(answer), await gen.asend(None)]
    await gen.aclose()

    assert [stop.result for stop in stops] == expected
    assert [m["content"] for m in _tool_messages(agent)] == expected


async def test_run_closed_while_sub_agents_run_keeps_finished_tool_results() -> None:
    calls = [
        ToolCall(id="c1", name="read_file", arguments={"path": "a.py"}),
        _spawn("s1", "a"),
        _spawn("s2", "b"),
    ]
    agent = Agent(
        provider=make_mock_provider([[StreamChunk(tool_calls=calls, finish_reason="tool_calls")]])
    )
    gen = agent.run("delegate", effort="medium")

    await gen.asend(None)  # PermissionRequest c1
    await gen.asend([True])  # PreToolUse c1
    await gen.asend(["data"])  # PostToolUse c1
    await gen.asend(None)  # PermissionRequest s1
    await gen.asend([True])  # PermissionRequest s2
    assert isinstance(await gen.asend([True]), SubagentStart)
    await gen.aclose()

    assert _tool_messages(agent) == [
        {"role": "tool", "tool_call_id": "c1", "content": "data"},
        {"role": "tool", "tool_call_id": "s1", "content": TOOL_INTERRUPTED_RESULT},
        {"role": "tool", "tool_call_id": "s2", "content": TOOL_INTERRUPTED_RESULT},
    ]
