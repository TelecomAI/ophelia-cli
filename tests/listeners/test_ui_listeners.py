"""Tests for the view-bound UI listeners and the approval listener.

A FakeView records every call, so these tests assert the listener contract without a
terminal, a prompt_toolkit app, or an agent.
"""

from unittest.mock import MagicMock

from src.events import (
    EventHandler,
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
from src.listeners import ListenerRegistry
from src.listeners.approval_listener import (
    CONFIRM_TITLE,
    describe,
    register_approval_listener,
)
from src.listeners.ui_listeners import register_ui_listeners
from src.main import build_runner
from src.provider import Provider
from src.tools import PermissionPolicy, ToolRegistry

Call = tuple[str, tuple[object, ...]]


class FakeView:
    """Records view calls instead of rendering them."""

    def __init__(self, *, approve: bool = False) -> None:
        self.calls: list[Call] = []
        self.approve = approve

    def append_thinking(self, text: str) -> None:
        self.calls.append(("append_thinking", (text,)))

    def append_text(self, text: str) -> None:
        self.calls.append(("append_text", (text,)))

    def count_tool(self) -> None:
        self.calls.append(("count_tool", ()))

    def set_status(self, text: str) -> None:
        self.calls.append(("set_status", (text,)))

    def append_tool_result(self, tool_name: str, result: str) -> None:
        self.calls.append(("append_tool_result", (tool_name, result)))

    def append_note(self, text: str) -> None:
        self.calls.append(("append_note", (text,)))

    def end_turn(self, final_text: str | None = None) -> None:
        self.calls.append(("end_turn", (final_text,)))

    async def confirm(self, title: str, body: str) -> bool:
        self.calls.append(("confirm", (title, body)))
        return self.approve


def make_registry(view: FakeView) -> ListenerRegistry:
    registry = ListenerRegistry()
    register_ui_listeners(registry, view)
    return registry


async def test_thinking_event_appends_a_thinking_chunk():
    view = FakeView()
    await make_registry(view).dispatch(ThinkingDisplay(text="Let me check."))

    assert view.calls == [("append_thinking", ("Let me check.",))]


async def test_message_event_appends_a_message_chunk():
    view = FakeView()
    await make_registry(view).dispatch(MessageDisplay(text="Here you go."))

    assert view.calls == [("append_text", ("Here you go.",))]


async def test_pre_tool_use_counts_the_tool_and_sets_the_status():
    view = FakeView()
    await make_registry(view).dispatch(PreToolUse(id="1", tool_name="run_bash", args={}))

    assert view.calls == [("count_tool", ()), ("set_status", ("Running run_bash",))]


async def test_post_tool_use_renders_the_tool_name_and_result():
    view = FakeView()
    event = PostToolUse(id="1", tool_name="run_bash", result="total 0")

    await make_registry(view).dispatch(event)

    assert view.calls == [("append_tool_result", ("run_bash", "total 0"))]


async def test_post_tool_use_renders_a_denial_without_a_pre_tool_use():
    """The agent emits a lone PostToolUse when the user denies the call."""
    view = FakeView()
    event = PostToolUse(id="1", tool_name="run_bash", result="Tool call denied by user")

    await make_registry(view).dispatch(event)

    assert view.calls == [("append_tool_result", ("run_bash", "Tool call denied by user"))]
    assert "count_tool" not in [name for name, _ in view.calls]


async def test_stop_closes_the_turn_with_the_final_text():
    view = FakeView()
    await make_registry(view).dispatch(Stop(text="All done."))

    assert view.calls == [("end_turn", ("All done.",))]


async def test_subagent_start_counts_the_run_and_names_the_task():
    view = FakeView()
    event = SubagentStart(subagents=(SubagentTask(id="1", task="analyse the csv", effort="high"),))

    await make_registry(view).dispatch(event)

    assert view.calls == [
        ("count_tool", ()),
        ("append_note", ("Sous-chef: analyse the csv",)),
        ("set_status", ("Sous-chef: analyse the csv",)),
    ]


async def test_subagent_start_counts_every_run_and_lists_the_tasks():
    view = FakeView()
    event = SubagentStart(
        subagents=(
            SubagentTask(id="1", task="analyse the csv"),
            SubagentTask(id="2", task="write the report", effort="low"),
        )
    )

    await make_registry(view).dispatch(event)

    assert view.calls == [
        ("count_tool", ()),
        ("append_note", ("Sous-chef: analyse the csv",)),
        ("count_tool", ()),
        ("append_note", ("Sous-chef: write the report",)),
        ("set_status", ("2 sous-chefs: analyse the csv; write the report",)),
    ]


async def test_child_handler_sends_nothing_to_the_view_except_approval():
    view = FakeView(approve=True)
    runner = build_runner(MagicMock(spec=Provider), view)
    assert runner.subagent_factory is not None

    child = runner.subagent_factory(
        SubagentTask(id="child_1", task="inspect the project", effort="low")
    )

    assert child.subagent_factory is None
    assert child.agent.provider is runner.agent.provider
    assert child.agent.max_turns == runner.agent.max_turns
    assert child.agent.output_schema is None
    assert child.handler.tool_registry is not runner.handler.tool_registry
    assert child.handler.listener_registry is not runner.handler.listener_registry
    parent_tools = {tool["function"]["name"] for tool in runner.agent.tools}
    child_tools = {tool["function"]["name"] for tool in child.agent.tools}
    assert "spawn_agent" in parent_tools
    assert child_tools == parent_tools - {"spawn_agent"}

    events = [
        ThinkingDisplay(text="thinking"),
        MessageDisplay(text="message"),
        PreToolUse(id="call_1", tool_name="unknown", args={}),
        PostToolUse(id="call_1", tool_name="read_file", result="result"),
        SubagentStart(subagents=(SubagentTask(id="child_2", task="nested"),)),
        SubagentStop(id="child_2", task="nested", result="done"),
        InvalidContentSchema(text="invalid"),
        Stop(text="done"),
    ]
    for event in events:
        await child.handler.process(event)

    assert view.calls == []

    unrestricted = await child.handler.process(
        PermissionRequest(id="call_2", tool_name="read_file", args={})
    )
    assert unrestricted == [True]
    assert view.calls == []

    restricted = await child.handler.process(
        PermissionRequest(id="call_3", tool_name="run_bash", args={"command": "ls"})
    )
    assert restricted == [True]
    assert view.calls == [
        ("confirm", (CONFIRM_TITLE, "Tool: run_bash\nArguments: {'command': 'ls'}"))
    ]


async def test_subagent_stop_renders_under_spawn_agent():
    view = FakeView()
    event = SubagentStop(id="1", task="analyse the csv", result="3 columns")

    await make_registry(view).dispatch(event)

    assert view.calls == [("append_tool_result", ("spawn_agent", "3 columns"))]


async def test_invalid_content_is_shown_as_a_note():
    view = FakeView()
    await make_registry(view).dispatch(InvalidContentSchema(text="Invalid JSON content"))

    assert view.calls == [("append_note", ("Invalid JSON content",))]


async def test_every_registered_event_type_produces_a_view_call():
    view = FakeView()
    registry = make_registry(view)
    events = [
        ThinkingDisplay(text="t"),
        MessageDisplay(text="m"),
        PreToolUse(id="1", tool_name="read_file", args={}),
        PostToolUse(id="1", tool_name="read_file", result="r"),
        SubagentStart(subagents=(SubagentTask(id="2", task="t"),)),
        SubagentStop(id="2", task="t", result="r"),
        InvalidContentSchema(text="i"),
        Stop(text="s"),
    ]

    for event in events:
        assert await registry.dispatch(event), f"no listener handled {type(event).__name__}"


async def test_display_listeners_do_not_register_approval():
    """Approval must be registered explicitly: a silent listener means denied."""
    view = FakeView()
    registry = make_registry(view)

    assert await registry.dispatch(PermissionRequest(id="1", tool_name="run_bash", args={})) == []


async def test_approval_listener_returns_true_when_the_user_allows():
    view = FakeView(approve=True)
    registry = ListenerRegistry()
    register_approval_listener(registry, view)

    answers = await registry.dispatch(
        PermissionRequest(id="1", tool_name="run_bash", args={"command": "ls"})
    )

    assert answers == [True]
    assert view.calls == [
        (
            "confirm",
            (
                CONFIRM_TITLE,
                "Tool: run_bash\nArguments: {'command': 'ls'}",
            ),
        )
    ]


async def test_approval_listener_returns_false_when_the_user_declines():
    view = FakeView(approve=False)
    registry = ListenerRegistry()
    register_approval_listener(registry, view)

    answers = await registry.dispatch(PermissionRequest(id="1", tool_name="write_file", args={}))

    assert answers == [False]


def test_describe_mentions_the_tool_and_its_arguments():
    body = describe(PermissionRequest(id="1", tool_name="write_file", args={"path": "a.txt"}))

    assert "write_file" in body
    assert "a.txt" in body


async def test_restricted_tool_asks_the_view_through_the_event_handler():
    view = FakeView(approve=True)
    registry = ListenerRegistry()
    register_approval_listener(registry, view)
    tools = ToolRegistry(PermissionPolicy(require_permission_for=["run_bash"]))
    handler = EventHandler(tools, registry)

    answers = await handler.process(
        PermissionRequest(id="1", tool_name="run_bash", args={"command": "ls"})
    )

    assert answers == [True]
    assert [name for name, _ in view.calls] == ["confirm"]


async def test_unrestricted_tool_is_approved_without_asking_the_view():
    view = FakeView(approve=False)
    registry = ListenerRegistry()
    register_approval_listener(registry, view)
    tools = ToolRegistry(PermissionPolicy(require_permission_for=["run_bash"]))
    handler = EventHandler(tools, registry)

    answers = await handler.process(PermissionRequest(id="1", tool_name="read_file", args={}))

    assert answers == [True]
    assert view.calls == []


async def test_missing_approval_listener_makes_the_handler_return_none():
    """Documents the deny-by-default behaviour the agent relies on."""
    view = FakeView(approve=True)
    registry = make_registry(view)
    tools = ToolRegistry(PermissionPolicy(require_permission_for=["run_bash"]))
    handler = EventHandler(tools, registry)

    answers = await handler.process(
        PermissionRequest(id="1", tool_name="run_bash", args={"command": "ls"})
    )

    assert answers is None
