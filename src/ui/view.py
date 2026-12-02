"""Turns the conversation into text and owns every terminal-side side effect.

This module knows about turns, never about agent events: listeners call its methods
and it re-renders what it is told. The terminal itself is owned by the application
shell in :mod:`src.ui.app`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from src.ui.app import OpheliaApp
from src.ui.components import header_component, to_ansi
from src.ui.transcript import Turn, render_turn

DEFAULT_MODEL_NAME = "Claude Fable 5.1"
DEFAULT_CONTEXT_SIZE = "1M"
DEFAULT_QUOTE = "Fix the bug, you must.\nBlame the compiler, you shall not."

SubmitHandler = Callable[[str], Awaitable[bool]]


class OpheliaView:
    """Terminal view for Ophelia: header, transcript, live status and prompt bar."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        context_size: str = DEFAULT_CONTEXT_SIZE,
        quote: str = DEFAULT_QUOTE,
    ) -> None:
        self.model_name = model_name
        self.context_size = context_size
        self.quote = quote
        self.history: list[Turn] = []
        self._current: Turn | None = None
        self._final_texts: dict[int, str | None] = {}
        self._rendered: dict[int, tuple[int, str]] = {}
        self._header: tuple[int, str] | None = None
        self._app = OpheliaApp(render_transcript=self._transcript_text)

    # ---------------------------------------------------------------- lifecycle

    async def run(self, on_submit: SubmitHandler) -> None:
        """Run the interactive UI, handing each submitted prompt to ``on_submit``."""
        await self._app.run(on_submit)

    # ------------------------------------------------------------------- turn

    def begin_turn(self, prompt: str) -> None:
        """Start a turn and show it live while the agent works."""
        self._current = Turn(prompt=prompt)
        self._app.refresh()

    def set_status(self, text: str) -> None:
        """Update the spinner caption, e.g. to the tool that is running."""
        self._turn.status_text = text
        self._app.refresh()

    def count_tool(self) -> None:
        """Count one tool (or sub-agent) that actually started running."""
        self._turn.tool_count += 1

    def append_thinking(self, text: str) -> None:
        """Accumulate a streamed reasoning chunk."""
        self._turn.extend_thinking(text)
        self._app.refresh()

    def append_text(self, text: str) -> None:
        """Accumulate a streamed assistant message chunk."""
        self._turn.extend_text(text)
        self._app.refresh()

    def append_tool_result(self, tool_name: str, result: str) -> None:
        """Show the one-line result of a tool call."""
        self._turn.add_tool(tool_name, result)
        self._app.refresh()

    def append_note(self, text: str) -> None:
        """Show a one-line notice, e.g. a sub-agent starting."""
        self._turn.note(text)
        self._app.refresh()

    def end_turn(self, final_text: str | None = None) -> None:
        """Freeze the turn, keep it in the transcript and stop showing it as live."""
        turn = self._turn
        turn.finish()
        self.history.append(turn)
        self._final_texts[len(self.history) - 1] = final_text
        self._current = None
        self._app.refresh()

    def show_turn(self, turn: Turn) -> None:
        """Add an already-finished turn (preview fixtures, replay)."""
        self.history.append(turn)
        self._app.refresh()

    # --------------------------------------------------------------- approval

    async def confirm(self, title: str, body: str) -> bool:
        """Ask the user to approve an action; defaults to denying."""
        return await self._app.ask(title, body)

    # ---------------------------------------------------------------- internal

    @property
    def _turn(self) -> Turn:
        if self._current is None:
            raise RuntimeError("no turn in progress: call begin_turn() first")
        return self._current

    def _header_text(self, width: int) -> str:
        """Render the home header, cached per width."""
        if self._header is not None and self._header[0] == width:
            return self._header[1]
        header = header_component(self.model_name, self.context_size, self.quote)
        text = to_ansi(header, width)
        self._header = (width, text)
        return text

    def _transcript_text(self, width: int) -> str:
        """Render the header, every finished turn and the live turn at ``width``."""
        parts = [self._header_text(width)]
        parts.extend(self._turn_text(index, turn, width) for index, turn in enumerate(self.history))
        if self._current is not None:
            parts.append(to_ansi(render_turn(self._current), width))
        return "\n\n".join(part for part in parts if part)

    def _turn_text(self, index: int, turn: Turn, width: int) -> str:
        """Render one turn, caching finished turns per width."""
        cached = self._rendered.get(index)
        if cached is not None and cached[0] == width:
            return cached[1]
        text = to_ansi(render_turn(turn, final_text=self._final_texts.get(index)), width)
        if turn.finished:
            self._rendered[index] = (width, text)
        return text
