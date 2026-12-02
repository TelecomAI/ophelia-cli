"""UI listeners for agent events. Bodies are placeholders until the UI is implemented (issue #9)."""

from prompt_toolkit.shortcuts import radiolist_dialog
from rich.console import Console

console = Console()

from src.events import (
    MessageDisplay,
    PermissionRequest,
    PostToolUse,
    PreToolUse,
    Stop,
    SubagentStart,
    SubagentStop,
    ThinkingDisplay,
)
from src.listeners import ListenerRegistry


async def on_thinking(event: ThinkingDisplay) -> None:
    """Render a thinking update."""
    if event.text:
        console.print(f"{event.text}", style="dim cyan", markup=False)


async def on_message(event: MessageDisplay) -> None:
    """Stream a message chunk to the user."""
    if event.text:
        console.print(
            event.text,
            end="",
            markup=False,
            highlight=False,
        )


async def on_pre_tool_use(event: PreToolUse) -> None:
    """Show that a tool is about to run."""
    console.print(f"\n Running {event.tool_name}...", style="cyan", markup=False)


async def on_permission_request(event: PermissionRequest) -> bool:
    """Ask the user to approve a tool call."""

    answer = await radiolist_dialog(
        title="Permission Required",
        text=f"Tool: {event.tool_name}\nArguments: {event.args}",
        values=[
            (True, "Allow"),
            (False, "Deny"),
        ],
        default=False,
    ).run_async()

    return answer is True


async def on_post_tool_use(event: PostToolUse) -> None:
    """Show the result of a tool call."""
    console.print(f"\n Tool {event.tool_name} completed", style="green", markup=False)
    console.print(f"Result: {event.result}", style="dim", markup=False)


async def on_stop(event: Stop) -> None:
    """Show that the agent has finished."""
    console.print("\n Done! The agent has finished cooking.", style="bold green")


async def on_subagent_start(event: SubagentStart) -> None:
    """Show that a subagent has started."""
    console.print("\n A sous-chef has started cooking...", style="cyan")


async def on_subagent_stop(event: SubagentStop) -> None:
    """Show that a subagent has finished."""
    console.print("\n The sous-chef has finished cooking.", style="green")


def register_ui_listeners(registry: ListenerRegistry) -> None:
    """Register every UI listener on the registry, keyed by event type."""
    registry.register(ThinkingDisplay, on_thinking)
    registry.register(MessageDisplay, on_message)
    registry.register(PreToolUse, on_pre_tool_use)
    registry.register(PermissionRequest, on_permission_request)
    registry.register(PostToolUse, on_post_tool_use)
    registry.register(Stop, on_stop)
    registry.register(SubagentStart, on_subagent_start)
    registry.register(SubagentStop, on_subagent_stop)
