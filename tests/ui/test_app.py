"""Tests for the shell's viewport maths (no terminal involved)."""

from src.ui.app import (
    PROMPT_CHROME_WIDTH,
    PROMPT_MAX_ROWS,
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
