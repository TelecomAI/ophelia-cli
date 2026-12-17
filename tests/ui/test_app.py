"""Tests for the shell's viewport maths and approval queue (no terminal involved)."""

import asyncio

from src.ui.app import (
    PROMPT_CHROME_WIDTH,
    PROMPT_MAX_ROWS,
    OpheliaApp,
    prompt_rows,
    visible_slice,
    visible_top,
)


def test_prompt_takes_one_row_for_short_text():
    assert prompt_rows("hello", 100) == 1


def test_prompt_takes_one_row_when_empty():
    assert prompt_rows("", 100) == 1


def test_prompt_grows_one_row_per_wrapped_line():
    usable = 100 - PROMPT_CHROME_WIDTH

    assert prompt_rows("x" * (usable + 1), 100) == 2
    assert prompt_rows("x" * (usable * 3), 100) == 3


def test_prompt_grows_one_row_per_newline():
    assert prompt_rows("one\ntwo\nthree", 100) == 3


def test_prompt_height_is_capped():
    assert prompt_rows("\n".join(["line"] * 20), 100) == PROMPT_MAX_ROWS


def test_viewport_follows_the_newest_line_by_default():
    assert visible_top(total=100, rows=10, scroll_top=None) == 90


def test_viewport_keeps_a_manual_scroll_position():
    assert visible_top(total=100, rows=10, scroll_top=20) == 20


def test_viewport_clamps_a_scroll_position_past_the_bottom():
    assert visible_top(total=100, rows=10, scroll_top=999) == 90


def test_viewport_is_clamped_to_the_top():
    assert visible_top(total=100, rows=10, scroll_top=-5) == 0


def test_viewport_of_short_content_starts_at_the_top():
    assert visible_top(total=4, rows=10, scroll_top=None) == 0


def test_visible_slice_returns_the_window():
    assert visible_slice(list("abcdef"), 2, 3) == ["c", "d", "e"]


def test_visible_slice_past_the_end_is_clipped():
    assert visible_slice(list("abc"), 2, 5) == ["c"]


class _FakeLayout:
    def __init__(self) -> None:
        self.focused: list[object] = []

    def focus(self, widget: object) -> None:
        self.focused.append(widget)


class _FakeApplication:
    def __init__(self) -> None:
        self.layout = _FakeLayout()
        self.invalidated = 0

    def invalidate(self) -> None:
        self.invalidated += 1


def _make_shell(monkeypatch) -> tuple[OpheliaApp, _FakeApplication]:
    application = _FakeApplication()

    def fake_build(self):
        self._dialog_window = object()
        return application

    monkeypatch.setattr(OpheliaApp, "_build", fake_build)
    return OpheliaApp(render_transcript=lambda _width: ""), application


async def _wait_for_dialog(app: OpheliaApp, title: str) -> None:
    for _ in range(100):
        if app._approval is not None and app._approval.title == title:
            return
        await asyncio.sleep(0)
    raise AssertionError(f"approval dialog {title!r} did not open")


async def test_ask_queues_concurrent_requests_one_after_the_other(monkeypatch):
    app, application = _make_shell(monkeypatch)

    first = asyncio.create_task(app.ask("First", "body 1"))
    await _wait_for_dialog(app, "First")

    second = asyncio.create_task(app.ask("Second", "body 2"))
    await asyncio.sleep(0)

    assert app._approval is not None
    assert app._approval.title == "First"
    assert not second.done()

    app._resolve_approval(True)
    assert await first is True

    await _wait_for_dialog(app, "Second")
    assert not second.done()

    app._resolve_approval(False)
    assert await second is False
    assert app._approval is None
    assert application.layout.focused == [
        app._dialog_window,
        app._buffer,
        app._dialog_window,
        app._buffer,
    ]
