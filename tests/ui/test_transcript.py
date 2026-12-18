"""Tests for the transcript block model and its pure renderer."""

import io

from rich.console import Console

from src.ui.components import done_component
from src.ui.transcript import TextBlock, ThinkingBlock, ToolBlock, Turn, render_turn


def render(turn: Turn, *, final_text: str | None = None, width: int = 80) -> str:
    """Render a turn to plain text so tests can assert on what the user sees."""
    buffer = io.StringIO()
    console = Console(file=buffer, width=width, color_system=None)
    console.print(render_turn(turn, final_text=final_text))
    return buffer.getvalue()


def test_running_turn_shows_prompt_bar_and_status_but_no_done_line():
    output = render(Turn(prompt="Write some Python"))

    assert "Write some Python" in output
    assert "Cooking ..." in output
    assert "Done" not in output


def test_streamed_thinking_chunks_merge_into_a_single_step():
    turn = Turn(prompt="p")
    turn.extend_thinking("I will ")
    turn.extend_thinking("check the file.")
    turn.extend_thinking("")

    assert turn.blocks == [ThinkingBlock("I will check the file.")]
    output = render(turn)
    assert "I will check the file." in output
    assert output.count("*") == 1


def test_streamed_message_chunks_merge_into_one_block():
    turn = Turn(prompt="p")
    turn.extend_text("Here is ")
    turn.extend_text("the code:")

    assert turn.blocks == [TextBlock("Here is the code:")]
    assert "Here is the code:" in render(turn)


def test_final_text_rerenders_the_last_message_as_markdown():
    turn = Turn(prompt="p")
    turn.extend_text("Partial chunk that stops mid-sen")
    turn.finish()

    output = render(
        turn,
        final_text="Here is the code:\n\n```python\nimport pandas as pd\n```",
    )

    assert "import pandas as pd" in output
    assert "Partial chunk that stops mid-sen" not in output


def test_done_line_omits_tokens_when_the_event_carries_none():
    turn = Turn(prompt="p")
    turn.tool_count = 2
    turn.elapsed_seconds = 4.2
    turn.finish()

    output = render(turn)

    assert "Done (4.2s • 2 tools used)" in output
    assert "Tokens" not in output


def test_done_line_keeps_tokens_when_the_preview_provides_them():
    buffer = io.StringIO()
    Console(file=buffer, width=80, color_system=None).print(done_component("12.5s", "1k", 3))

    assert "Done (12.5s • 1k Tokens • 3 tools used)" in buffer.getvalue()


def test_elapsed_time_is_frozen_after_the_turn_finishes():
    turn = Turn(prompt="p")
    turn.elapsed_seconds = 12.5
    turn.finish()

    assert render(turn) == render(turn)
    assert "12.5s" in render(turn)


def test_lone_tool_result_without_pre_tool_use_still_renders():
    """The agent emits PostToolUse on its own for denied calls and invalid spawn args."""
    turn = Turn(prompt="p")
    turn.blocks.append(ToolBlock("run_bash", "Tool call denied by user"))

    output = render(turn)

    assert "run_bash" in output
    assert "Tool call denied by user" in output


def test_long_tool_output_is_truncated_to_its_first_line():
    result = "\n".join(f"line {index}" for index in range(31))
    turn = Turn(prompt="p")
    turn.blocks.append(ToolBlock("run_bash", result))

    output = render(turn)

    assert "line 0" in output
    assert "line 1 " not in output
    assert "(+30 more lines)" in output


def test_single_hidden_line_uses_the_singular_label():
    turn = Turn(prompt="p")
    turn.blocks.append(ToolBlock("read_file", "first\nsecond"))

    assert "(+1 more line)" in render(turn)


def test_markup_characters_in_tool_output_and_thinking_are_not_interpreted():
    turn = Turn(prompt="p")
    turn.extend_thinking("[bold]loud[/bold]")
    turn.blocks.append(ToolBlock("run_bash", "[/nope] err"))

    output = render(turn)

    assert "[bold]loud[/bold]" in output
    assert "[/nope] err" in output


def test_note_blocks_render_as_their_own_line():
    turn = Turn(prompt="p")
    turn.note("Sous-chef: analyse the csv")

    assert "Sous-chef: analyse the csv" in render(turn)
