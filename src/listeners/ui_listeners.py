"""UI listeners: translate agent events into calls on the Ophelia view.

The listeners own no terminal state. Each one forwards its event to the view, which
is the only thing that prints, so the same listeners work with the live UI, with a
preview harness, or with a fake view in tests.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from functools import partial
from typing import TYPE_CHECKING

from src.events import (
    InvalidContentSchema,
    MessageDisplay,
    PostToolUse,
    PreToolUse,
    Stop,
    SubagentStart,
    SubagentStop,
    ThinkingDisplay,
)
from src.listeners import ListenerRegistry

if TYPE_CHECKING:
    from src.ui.view import OpheliaView


async def on_thinking(view: OpheliaView, event: ThinkingDisplay) -> None:
    """Accumulate a streamed reasoning chunk into the open thinking block."""
    view.append_thinking(event.text)


async def on_message(view: OpheliaView, event: MessageDisplay) -> None:
    """Accumulate a streamed message chunk into the open text block."""
    view.append_text(event.text)


async def on_pre_tool_use(view: OpheliaView, event: PreToolUse) -> None:
    """Count the tool call and show what is running."""
    view.count_tool()
    view.set_status(f"Running {event.tool_name}")


async def on_post_tool_use(view: OpheliaView, event: PostToolUse) -> None:
    """Show the result of a tool call, including denials and invalid calls."""
    view.append_tool_result(event.tool_name, event.result)


async def on_stop(view: OpheliaView, event: Stop) -> None:
    """Close the turn. The text is the full answer, already streamed to the user."""
    view.end_turn(event.text)


async def on_subagent_start(view: OpheliaView, event: SubagentStart) -> None:
    """Count each sub-agent run, add a feed note and show what they are working on."""
    for subagent in event.subagents:
        view.count_tool()
        view.append_note(f"Sous-chef: {subagent.task}")
    tasks = [subagent.task for subagent in event.subagents]
    if len(tasks) == 1:
        view.set_status(f"Sous-chef: {tasks[0]}")
    else:
        view.set_status(f"{len(tasks)} sous-chefs: {'; '.join(tasks)}")


async def on_subagent_stop(view: OpheliaView, event: SubagentStop) -> None:
    """Show the sub-agent result under the tool that launched it."""
    view.append_tool_result("spawn_agent", event.result)


async def on_invalid_content(view: OpheliaView, event: InvalidContentSchema) -> None:
    """Surface a schema validation failure instead of dropping it silently."""
    view.append_note(event.text)


EVENT_LISTENERS: dict[type, Callable[..., Awaitable[None]]] = {
    ThinkingDisplay: on_thinking,
    MessageDisplay: on_message,
    PreToolUse: on_pre_tool_use,
    PostToolUse: on_post_tool_use,
    Stop: on_stop,
    SubagentStart: on_subagent_start,
    SubagentStop: on_subagent_stop,
    InvalidContentSchema: on_invalid_content,
}


def register_ui_listeners(registry: ListenerRegistry, view: OpheliaView) -> None:
    """Register every display listener on ``registry``, bound to ``view``."""
    for event_type, listener in EVENT_LISTENERS.items():
        registry.register(event_type, partial(listener, view))
