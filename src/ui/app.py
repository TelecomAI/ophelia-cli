"""Full-screen prompt_toolkit shell: header, scrollable transcript, prompt bar.

The shell owns exactly one :class:`prompt_toolkit` Application, which means one owner
of the terminal: the transcript is a viewport over the rendered conversation (header
included, so it scrolls away) and the prompt bar sits at the bottom and grows with its
text. While a tool call awaits approval the prompt bar gives way to the approval box,
so the conversation stays on screen and the input returns once the answer is in.

The transcript is rendered to ANSI text elsewhere; this module only decides which
lines of it are visible. Scrolling is a viewport offset rather than terminal
scrollback, because the application owns the alternate screen.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from prompt_toolkit import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import ANSI, FormattedText
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.key_processor import KeyPressEvent
from prompt_toolkit.layout import FormattedTextControl
from prompt_toolkit.layout.containers import (
    ConditionalContainer,
    HSplit,
    VSplit,
    Window,
)
from prompt_toolkit.layout.controls import BufferControl
from prompt_toolkit.layout.dimension import Dimension as D
from prompt_toolkit.layout.layout import Layout
from prompt_toolkit.layout.processors import AfterInput, ConditionalProcessor
from prompt_toolkit.output.color_depth import ColorDepth
from prompt_toolkit.styles import Style as PTStyle

from src.ui.components import (
    BACKGROUND_COLOR,
    GRAY_TEXT_COLOR,
    HORIZONTAL_MARGIN,
    PROMPT_BACKGROUND_COLOR,
    PROMPT_PLACEHOLDER,
    TEXT_COLOR,
    permission_component,
    to_ansi,
)

PROMPT_MAX_ROWS = 8
PROMPT_PREFIX = "> "
PROMPT_CONTINUATION = "  "

# Left margin + right margin + the one-column pad right of the text + the prompt glyph.
PROMPT_CHROME_WIDTH = HORIZONTAL_MARGIN * 2 + 1 + len(PROMPT_PREFIX)

SubmitHandler = Callable[[str], Awaitable[bool]]


def prompt_rows(text: str, columns: int) -> int:
    """Return how many rows the prompt bar needs for ``text`` at ``columns`` wide."""
    usable = max(1, columns - PROMPT_CHROME_WIDTH)
    rows = sum(max(1, math.ceil(len(line) / usable)) for line in text.split("\n"))
    return min(PROMPT_MAX_ROWS, max(1, rows))


def visible_top(total: int, rows: int, scroll_top: int | None) -> int:
    """Return the first visible line index; ``None`` means stick to the newest line."""
    max_top = max(0, total - rows)
    if scroll_top is None:
        return max_top
    return max(0, min(scroll_top, max_top))


def visible_slice(lines: Sequence[str], top: int, rows: int) -> list[str]:
    """Return the lines visible in a viewport of ``rows`` lines starting at ``top``."""
    return list(lines[top : top + rows])


@dataclass
class _Approval:
    """One open approval box."""

    title: str
    body: str
    allow: bool
    future: asyncio.Future[bool]


class OpheliaApp:
    """The single full-screen application: layout, key bindings and modal approval."""

    def __init__(self, *, render_transcript: Callable[[int], str]) -> None:
        self._render_transcript = render_transcript

        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._buffer = Buffer(multiline=True)
        self._scroll_top: int | None = None
        self._transcript_lines: list[str] = []
        self._approval: _Approval | None = None
        self._approval_lock = asyncio.Lock()

        self._app = self._build()

    # ------------------------------------------------------------------ lifecycle

    async def run(self, on_submit: SubmitHandler) -> None:
        """Run the application, handing every submitted prompt to ``on_submit``.

        ``on_submit`` returns False to leave the UI (``/exit``); returning True keeps
        the prompt bar open. Prompts are processed one at a time, in order, while the
        application keeps rendering.
        """
        app_task = asyncio.ensure_future(self._app.run_async())
        app_task.add_done_callback(lambda _: self._queue.put_nowait(None))
        try:
            while True:
                prompt = await self._queue.get()
                if prompt is None:
                    break
                if not await on_submit(prompt):
                    break
        finally:
            if not app_task.done() and not self._app.is_done:
                self._app.exit(result=None)
            await app_task

    def refresh(self) -> None:
        """Ask the application to repaint, e.g. after the transcript changed."""
        self._app.invalidate()

    async def ask(self, title: str, body: str) -> bool:
        """Take over the prompt bar with the approval box until the user answers.

        Concurrent requests wait for the current approval box to close, so parallel
        sub-agents get their answers one after the other instead of overwriting the
        open dialog.
        """
        async with self._approval_lock:
            loop = asyncio.get_running_loop()
            future: asyncio.Future[bool] = loop.create_future()
            self._approval = _Approval(title=title, body=body, allow=False, future=future)
            self._app.layout.focus(self._dialog_window)
            self._app.invalidate()
            try:
                return await future
            finally:
                self._approval = None
                self._app.layout.focus(self._buffer)
                self._app.invalidate()

    # --------------------------------------------------------------------- layout

    def _build(self) -> Application[None]:
        style = PTStyle.from_dict(
            {
                "": f"bg:{BACKGROUND_COLOR}",
                "canvas": f"bg:{BACKGROUND_COLOR}",
                "prompt": f"fg:{TEXT_COLOR} bg:{PROMPT_BACKGROUND_COLOR}",
                "placeholder": f"fg:{GRAY_TEXT_COLOR} bg:{PROMPT_BACKGROUND_COLOR}",
                "prompt-text": f"fg:{TEXT_COLOR} bg:{PROMPT_BACKGROUND_COLOR}",
            }
        )
        kb = self._build_key_bindings()

        empty = Condition(lambda: self._buffer.text == "")
        placeholder = ConditionalProcessor(
            AfterInput(FormattedText([("class:placeholder", PROMPT_PLACEHOLDER)])),
            filter=empty,
        )

        prompt_window = Window(
            content=BufferControl(
                buffer=self._buffer,
                input_processors=[placeholder],
                key_bindings=kb,
            ),
            wrap_lines=True,
            dont_extend_height=True,
            height=D(min=1, max=PROMPT_MAX_ROWS),
            style="class:prompt",
            get_line_prefix=self._prompt_prefix,
        )
        prompt_bar = VSplit(
            [
                Window(
                    width=HORIZONTAL_MARGIN,
                    char=" ",
                    dont_extend_height=True,
                    style="class:canvas",
                ),
                prompt_window,
                Window(width=1, char=" ", dont_extend_height=True, style="class:prompt"),
                Window(
                    width=HORIZONTAL_MARGIN,
                    char=" ",
                    dont_extend_height=True,
                    style="class:canvas",
                ),
            ]
        )

        self._transcript_window = Window(
            content=FormattedTextControl(self._transcript_fragment, show_cursor=False),
            wrap_lines=False,
            style="class:canvas",
        )
        self._dialog_window = Window(
            content=FormattedTextControl(
                self._dialog_fragment,
                show_cursor=False,
                focusable=True,
            ),
            dont_extend_height=True,
            wrap_lines=False,
            style="class:canvas",
        )
        dialog_bar = VSplit(
            [
                Window(width=HORIZONTAL_MARGIN, char=" ", style="class:canvas"),
                self._dialog_window,
                Window(width=HORIZONTAL_MARGIN, char=" ", style="class:canvas"),
            ]
        )

        modal = Condition(lambda: self._approval is not None)
        root = HSplit(
            [
                self._transcript_window,
                Window(
                    content=FormattedTextControl(self._hint_fragment, show_cursor=False),
                    height=1,
                    dont_extend_height=True,
                    wrap_lines=False,
                    style="class:canvas",
                ),
                ConditionalContainer(prompt_bar, filter=~modal),
                ConditionalContainer(dialog_bar, filter=modal),
                Window(height=1, char=" ", style="class:canvas"),
            ],
            style="class:canvas",
        )
        return Application(
            layout=Layout(root),
            key_bindings=kb,
            style=style,
            color_depth=ColorDepth.DEPTH_24_BIT,
            full_screen=True,
            mouse_support=False,
        )

    def _prompt_prefix(self, line_number: int, wrap_count: int) -> FormattedText:
        marker = PROMPT_PREFIX if (line_number == 0 and wrap_count == 0) else PROMPT_CONTINUATION
        return FormattedText([("class:prompt-text", marker)])

    # ---------------------------------------------------------------- key bindings

    def _build_key_bindings(self) -> KeyBindings:
        kb = KeyBindings()
        modal = Condition(lambda: self._approval is not None)
        empty_prompt = Condition(lambda: self._buffer.text == "")

        @kb.add("enter", filter=~modal)
        def _submit(event: KeyPressEvent) -> None:
            text = event.app.current_buffer.text.strip()
            if not text:
                return
            event.app.current_buffer.reset()
            self._scroll_top = None
            self._queue.put_nowait(text)

        @kb.add("c-j", filter=~modal)
        @kb.add("escape", "enter", filter=~modal)
        def _newline(event: KeyPressEvent) -> None:
            event.app.current_buffer.insert_text("\n")

        @kb.add("pageup", filter=~modal)
        def _page_up(event: KeyPressEvent) -> None:
            self._scroll_by(-self._page())

        @kb.add("pagedown", filter=~modal)
        def _page_down(event: KeyPressEvent) -> None:
            self._scroll_by(self._page())

        @kb.add("up", filter=~modal & empty_prompt)
        def _line_up(event: KeyPressEvent) -> None:
            self._scroll_by(-1)

        @kb.add("down", filter=~modal & empty_prompt)
        def _line_down(event: KeyPressEvent) -> None:
            self._scroll_by(1)

        @kb.add("c-c")
        @kb.add("c-d")
        def _quit(event: KeyPressEvent) -> None:
            # Exit now, and wake the run loop so it does not wait for another prompt.
            self._queue.put_nowait(None)
            event.app.exit(result=None)

        def toggle(event: KeyPressEvent) -> None:
            if self._approval is not None:
                self._approval.allow = not self._approval.allow
                self._app.invalidate()

        for key in ("left", "right", "tab", "s-tab"):
            kb.add(key, filter=modal)(toggle)

        @kb.add("enter", filter=modal)
        def _accept(event: KeyPressEvent) -> None:
            self._resolve_approval(self._approval.allow if self._approval else False)

        @kb.add("escape", filter=modal)
        @kb.add("c-c", filter=modal)
        def _decline(event: KeyPressEvent) -> None:
            self._resolve_approval(False)

        @kb.add("y", filter=modal)
        @kb.add("Y", filter=modal)
        @kb.add("a", filter=modal)
        def _approve(event: KeyPressEvent) -> None:
            self._resolve_approval(True)

        @kb.add("n", filter=modal)
        @kb.add("N", filter=modal)
        @kb.add("d", filter=modal)
        def _reject(event: KeyPressEvent) -> None:
            self._resolve_approval(False)

        return kb

    def _resolve_approval(self, answer: bool) -> None:
        approval = self._approval
        if approval is not None and not approval.future.done():
            approval.future.set_result(answer)

    # -------------------------------------------------------------------- viewport

    def _size(self) -> tuple[int, int]:
        size = self._app.output.get_size()
        return size.columns, size.rows

    def _bottom_rows(self, columns: int) -> int:
        """Rows taken by the prompt bar, or by the approval box while it is open."""
        if self._approval is not None:
            _, _, rows = self._dialog_box()
            return rows
        return prompt_rows(self._buffer.text, columns)

    def _body_rows(self, columns: int) -> int:
        _, rows = self._size()
        return max(1, rows - self._bottom_rows(columns) - 2)

    def _page(self) -> int:
        columns, _ = self._size()
        return max(1, self._body_rows(columns) - 1)

    def _scroll_by(self, delta: int) -> None:
        columns, _ = self._size()
        rows = self._body_rows(columns)
        total = len(self._transcript_lines)
        max_top = max(0, total - rows)
        current = visible_top(total, rows, self._scroll_top)
        target = max(0, min(current + delta, max_top))
        self._scroll_top = None if target >= max_top else target
        self._app.invalidate()

    def _hint_fragment(self) -> FormattedText:
        """Show the scroll position, or how to start a new line while composing."""
        if self._scroll_top is None:
            if not self._buffer.text:
                return FormattedText([])
            text = "  ↵ sends · ctrl+j or esc+enter starts a new line"
            return FormattedText([(f"fg:{GRAY_TEXT_COLOR} bg:{BACKGROUND_COLOR}", text)])
        columns, _ = self._size()
        rows = self._body_rows(columns)
        total = len(self._transcript_lines)
        top = visible_top(total, rows, self._scroll_top)
        text = f"  ↑ {top} lines above · PgDn or ↓ to return"
        return FormattedText([(f"fg:{GRAY_TEXT_COLOR} bg:{BACKGROUND_COLOR}", text)])

    def _transcript_fragment(self) -> ANSI:
        columns, _ = self._size()
        rows = self._body_rows(columns)
        text = self._render_transcript(columns)
        self._transcript_lines = text.split("\n") if text else []
        top = visible_top(len(self._transcript_lines), rows, self._scroll_top)
        return ANSI("\n".join(visible_slice(self._transcript_lines, top, rows)))

    # --------------------------------------------------------------------- dialog

    def _dialog_box(self) -> tuple[str, int, int]:
        """Return the approval box rendered to ANSI, its width and its height."""
        approval = self._approval
        if approval is None:
            return "", 0, 0
        columns, _ = self._size()
        width = max(10, columns - HORIZONTAL_MARGIN * 2)
        text = to_ansi(
            permission_component(
                approval.title,
                approval.body,
                allow_selected=approval.allow,
            ),
            width,
        )
        return text, width, text.count("\n") + 1

    def _dialog_fragment(self) -> ANSI:
        text, _, _ = self._dialog_box()
        return ANSI(text)
