"""Turn/block model for the Ophelia transcript.

A turn is stored as structured blocks instead of pre-formatted strings, so the same
data can be rendered live while streaming, replayed on terminal resize, and asserted
on in tests. Rendering lives in :func:`render_turn`, which is pure: it depends only
on the turn it is given.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from rich.console import ConsoleRenderable, Group

from src.ui.components import (
    assistant_response_component,
    blank_line,
    done_component,
    prose_component,
    status_component,
    step_component,
    tool_result_component,
    user_prompt_component,
)


@dataclass(frozen=True)
class ThinkingBlock:
    """One streamed reasoning block, accumulated across provider chunks."""

    text: str


@dataclass(frozen=True)
class TextBlock:
    """One assistant message, accumulated across streamed chunks."""

    text: str


@dataclass(frozen=True)
class ToolBlock:
    """The result of one tool call (or of one sub-agent run)."""

    tool_name: str
    result: str


@dataclass(frozen=True)
class NoteBlock:
    """A one-line notice, e.g. a sub-agent starting or an invalid schema."""

    text: str


Block = ThinkingBlock | TextBlock | ToolBlock | NoteBlock

DEFAULT_STATUS = "Cooking ..."


@dataclass
class Turn:
    """One user prompt and everything the assistant produced in response."""

    prompt: str
    blocks: list[Block] = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)
    elapsed_seconds: float | None = None
    tool_count: int = 0
    tokens: str | None = None
    finished: bool = False
    status_text: str = DEFAULT_STATUS

    @property
    def elapsed(self) -> str:
        """Return the turn duration; frozen once the turn is finished."""
        if self.elapsed_seconds is not None:
            return f"{self.elapsed_seconds:.1f}s"
        return f"{time.monotonic() - self.started:.1f}s"

    def extend_thinking(self, text: str) -> None:
        """Append streamed reasoning to the open thinking block, or start one."""
        if self.blocks and isinstance(last := self.blocks[-1], ThinkingBlock):
            self.blocks[-1] = ThinkingBlock(last.text + text)
        else:
            self.blocks.append(ThinkingBlock(text))

    def extend_text(self, text: str) -> None:
        """Append a streamed message chunk to the open text block, or start one."""
        if self.blocks and isinstance(last := self.blocks[-1], TextBlock):
            self.blocks[-1] = TextBlock(last.text + text)
        else:
            self.blocks.append(TextBlock(text))

    def note(self, text: str) -> None:
        """Append a one-line notice."""
        self.blocks.append(NoteBlock(text))

    def add_tool(self, tool_name: str, result: str) -> None:
        """Append the one-line result of a tool call or sub-agent run."""
        self.blocks.append(ToolBlock(tool_name, result))

    def finish(self) -> None:
        """Mark the turn finished and freeze its duration."""
        if not self.finished:
            if self.elapsed_seconds is None:
                self.elapsed_seconds = time.monotonic() - self.started
            self.finished = True


def render_turn(turn: Turn, *, final_text: str | None = None) -> Group:
    """Render one turn as a rich group.

    Args:
        turn (Turn): The turn to render.
        final_text (str | None, optional): Complete assistant message that supersedes the
            last streamed text block. Passing it lets the final message be re-rendered as
            markdown/code once the turn ends, instead of parsing half-arrived chunks.
            Finished turns are always rendered as markdown, streaming turns as plain text.

    Returns:
        Group: Renderables for the prompt bar, every block, and the status or Done line.
    """
    parts: list[ConsoleRenderable] = [user_prompt_component(turn.prompt)]
    last_text_index = -1
    for index, block in enumerate(turn.blocks):
        if isinstance(block, TextBlock):
            last_text_index = index

    for index, block in enumerate(turn.blocks):
        parts.append(blank_line())
        if isinstance(block, ThinkingBlock):
            parts.append(step_component(block.text.rstrip()))
        elif isinstance(block, TextBlock):
            text = final_text if (final_text and index == last_text_index) else block.text
            parts.append(
                assistant_response_component(text) if turn.finished else prose_component(text)
            )
        elif isinstance(block, ToolBlock):
            parts.append(tool_result_component(block.tool_name, block.result))
        else:
            parts.append(step_component(block.text))

    parts.append(blank_line())
    if turn.finished:
        parts.append(done_component(turn.elapsed, turn.tokens, turn.tool_count))
    else:
        parts.append(status_component(turn.status_text))
    return Group(*parts)
