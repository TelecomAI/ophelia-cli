"""Standalone harness that renders the Ophelia interface without the agent.

It exists so the UI and its listeners can be developed and reviewed while the main
loop does not exist yet: ``python -m src.ui --preview`` renders a fabricated
conversation from a finished turn, then every typed prompt is played as a scripted
event stream dispatched through the real listener registry.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
from typing import Any

from src.events import (
    Event,
    MessageDisplay,
    PermissionRequest,
    PostToolUse,
    PreToolUse,
    Stop,
    ThinkingDisplay,
)
from src.listeners import ListenerRegistry
from src.listeners.approval_listener import register_approval_listener
from src.listeners.ui_listeners import register_ui_listeners
from src.ui.transcript import ThinkingBlock, Turn
from src.ui.view import OpheliaView

PREVIEW_PROMPT = (
    "Write a simple Python code that opens a CSV file and loads the data into a variable df."
)
PREVIEW_STEPS = (
    "I will verify the .csv file structure.",
    "I will create a Python script to load the data.",
)
PREVIEW_RESPONSE = (
    "Here is the standard Python code using the pandas library to read a CSV file:\n\n"
    "```python\n"
    "import pandas as pd\n\n"
    "# Load the CSV file into a DataFrame\n"
    "df = pd.read_csv('your_file.csv')\n"
    "```"
)
PREVIEW_ELAPSED_SECONDS = 12.5
PREVIEW_TOKENS = "1k"
PREVIEW_TOOLS = 3

PREVIEW_TOOL_RESULT = "id,name\n1,a\n2,b\n3,c"
DENIED_RESULT = "Tool call denied by user"

SCRIPTED_EVENT_DELAY_SECONDS = 0.18
STREAM_CHUNK_SIZE = 12
EXIT_COMMANDS = frozenset({"/exit", "/quit"})


@dataclass(frozen=True)
class ScriptedToolCall:
    """A tool call the harness answers in place of the agent."""

    id: str
    tool_name: str
    args: dict[str, Any] = field(default_factory=dict)
    result: str = ""


def build_preview_turn() -> Turn:
    """Return the reference conversation shown in app-preview.png as a finished turn."""
    turn = Turn(prompt=PREVIEW_PROMPT)
    turn.blocks.extend(ThinkingBlock(step) for step in PREVIEW_STEPS)
    turn.extend_text(PREVIEW_RESPONSE)
    turn.tool_count = PREVIEW_TOOLS
    turn.tokens = PREVIEW_TOKENS
    turn.elapsed_seconds = PREVIEW_ELAPSED_SECONDS
    turn.finish()
    return turn


def build_registry(view: OpheliaView) -> ListenerRegistry:
    """Register the display listeners and the approval listener on a fresh registry."""
    registry = ListenerRegistry()
    register_ui_listeners(registry, view)
    register_approval_listener(registry, view)
    return registry


async def _dispatch(registry: ListenerRegistry, event: Event) -> list[Any]:
    """Dispatch one scripted event with a pause so the live region is visible."""
    await asyncio.sleep(SCRIPTED_EVENT_DELAY_SECONDS)
    return await registry.dispatch(event)


async def _run_tool(registry: ListenerRegistry, call: ScriptedToolCall) -> None:
    """Mirror the agent: ask for permission, then run the tool or record a denial."""
    answers = await _dispatch(
        registry,
        PermissionRequest(id=call.id, tool_name=call.tool_name, args=call.args),
    )
    approved = bool(answers) and all(answer is True for answer in answers)
    if not approved:
        await _dispatch(
            registry,
            PostToolUse(id=call.id, tool_name=call.tool_name, result=DENIED_RESULT),
        )
        return

    await _dispatch(
        registry,
        PreToolUse(id=call.id, tool_name=call.tool_name, args=call.args),
    )
    await _dispatch(
        registry,
        PostToolUse(id=call.id, tool_name=call.tool_name, result=call.result),
    )


def _stream_chunks(text: str, size: int = STREAM_CHUNK_SIZE) -> list[str]:
    return [text[index : index + size] for index in range(0, len(text), size)]


async def _run_scripted_turn(
    view: OpheliaView,
    registry: ListenerRegistry,
    prompt: str,
) -> None:
    """Play one turn as an event stream, exactly like the agent loop will."""
    view.begin_turn(prompt)

    if "csv" in prompt.lower():
        response = PREVIEW_RESPONSE
        await _dispatch(registry, ThinkingDisplay(text=PREVIEW_STEPS[0]))
        await _run_tool(
            registry,
            ScriptedToolCall(
                id="call_preview_read",
                tool_name="read_file",
                args={"path": "data.csv"},
                result=PREVIEW_TOOL_RESULT,
            ),
        )
        await _dispatch(registry, ThinkingDisplay(text=PREVIEW_STEPS[1]))
    else:
        response = f"Received prompt: {prompt}"
        await _dispatch(registry, ThinkingDisplay(text="Analyzing your request."))

    for chunk in _stream_chunks(response):
        await _dispatch(registry, MessageDisplay(text=chunk))

    await _dispatch(registry, Stop(text=response))


async def run_preview(view: OpheliaView, *, show_conversation: bool = False) -> None:
    """Render the home screen, optionally a reference turn, then loop on prompts."""
    registry = build_registry(view)
    if show_conversation:
        view.show_turn(build_preview_turn())

    async def handle(prompt: str) -> bool:
        if prompt in EXIT_COMMANDS:
            return False
        await _run_scripted_turn(view, registry, prompt)
        return True

    await view.run(handle)


def main() -> None:
    """Entry point for the standalone UI preview or interactive shell."""
    parser = argparse.ArgumentParser(description="Run the Ophelia terminal UI.")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Render the reference app-preview conversation before the prompt bar.",
    )
    args = parser.parse_args()
    asyncio.run(run_preview(OpheliaView(), show_conversation=args.preview))


if __name__ == "__main__":
    main()
