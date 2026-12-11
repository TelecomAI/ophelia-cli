"""Unit tests for the ``ask_user`` tool schema and validation (#57)."""

import json
from typing import Any

import pytest

from src.tools.ask_user import MAX_OPTIONS, SCHEMA, validate_ask_user_args


def test_schema_contract() -> None:
    """Verify SCHEMA follows the OpenAI/LiteLLM function format."""
    assert SCHEMA["type"] == "function"
    fn = SCHEMA["function"]
    assert fn["name"] == "ask_user"
    assert isinstance(fn["description"], str) and fn["description"].strip()

    params = fn["parameters"]
    assert params["type"] == "object"
    assert set(params["required"]) == {"question", "options", "default"}
    assert set(params["properties"].keys()) == {"question", "options", "default"}

    question_prop = params["properties"]["question"]
    assert question_prop["type"] == "string"

    options_prop = params["properties"]["options"]
    assert options_prop["type"] == "array"
    assert options_prop["items"] == {"type": "string"}

    default_prop = params["properties"]["default"]
    assert default_prop["type"] == "string"


def test_schema_is_json_serializable() -> None:
    """Verify SCHEMA round-trips cleanly through JSON for LLM provider payloads."""
    assert json.loads(json.dumps(SCHEMA)) == SCHEMA


def test_validate_args_returns_normalized_values() -> None:
    """Verify valid arguments pass through with the options as a tuple."""
    question, options, default = validate_ask_user_args("Which file?", ["a.py", "b.py"], "a.py")
    assert question == "Which file?"
    assert options == ("a.py", "b.py")
    assert isinstance(options, tuple)
    assert default == "a.py"


def test_validate_args_accepts_json_tool_call_payload() -> None:
    """Verify LLM JSON tool-call argument payloads unpack cleanly."""
    payload: dict[str, Any] = json.loads(
        '{"question": "Which file?", "options": ["a.py", "b.py"], "default": "b.py"}'
    )
    question, options, default = validate_ask_user_args(**payload)
    assert (question, options, default) == ("Which file?", ("a.py", "b.py"), "b.py")


def test_validate_args_rejects_unexpected_tool_call_kwargs() -> None:
    """Verify unknown keyword arguments in a tool-call payload raise TypeError."""
    payload: dict[str, Any] = json.loads(
        '{"question": "Which file?", "options": ["a.py"], "default": "a.py", "timeout": 30}'
    )
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        validate_ask_user_args(**payload)


@pytest.mark.parametrize("bad_question", [None, 0, 123, True, b"q", ["q"], {"q": "x"}])
def test_validate_args_invalid_question_type(bad_question: Any) -> None:
    """Verify non-string question values raise TypeError."""
    with pytest.raises(TypeError, match="question must be a string"):
        validate_ask_user_args(bad_question, ["a"], "a")


@pytest.mark.parametrize("blank_question", ["", " ", "\t", "\n", "  \n  "])
def test_validate_args_empty_or_blank_question(blank_question: str) -> None:
    """Verify empty or whitespace-only question values raise ValueError."""
    with pytest.raises(ValueError, match="question cannot be empty"):
        validate_ask_user_args(blank_question, ["a"], "a")


@pytest.mark.parametrize("bad_options", [None, 0, "a", {"a": 1}, b"ab"])
def test_validate_args_invalid_options_type(bad_options: Any) -> None:
    """Verify non-sequence options values (including bare strings) raise TypeError."""
    with pytest.raises(TypeError, match="options must be a list of strings"):
        validate_ask_user_args("Which file?", bad_options, "a")  # type: ignore[arg-type]


def test_validate_args_empty_options() -> None:
    """Verify an empty option list is rejected."""
    with pytest.raises(ValueError, match="at least one option"):
        validate_ask_user_args("Which file?", [], "a")


def test_validate_args_too_many_options() -> None:
    """Verify more than MAX_OPTIONS options are rejected."""
    options = [f"option-{i}" for i in range(MAX_OPTIONS + 1)]
    with pytest.raises(ValueError, match=f"more than {MAX_OPTIONS}"):
        validate_ask_user_args("Which file?", options, options[0])


@pytest.mark.parametrize("bad_option", [0, None, True, ["nested"]])
def test_validate_args_non_string_option(bad_option: Any) -> None:
    """Verify non-string entries in the options list raise TypeError."""
    with pytest.raises(TypeError, match="options must only contain strings"):
        validate_ask_user_args("Which file?", ["a.py", bad_option], "a.py")  # type: ignore[list-item]


@pytest.mark.parametrize("blank_option", ["", " ", "\n"])
def test_validate_args_blank_option(blank_option: str) -> None:
    """Verify empty or whitespace-only options raise ValueError."""
    with pytest.raises(ValueError, match="empty or whitespace-only"):
        validate_ask_user_args("Which file?", ["a.py", blank_option], "a.py")


@pytest.mark.parametrize("bad_default", [None, 0, True, ["a.py"], b"a.py"])
def test_validate_args_invalid_default_type(bad_default: Any) -> None:
    """Verify non-string default values raise TypeError."""
    with pytest.raises(TypeError, match="default must be a string"):
        validate_ask_user_args("Which file?", ["a.py"], bad_default)  # type: ignore[arg-type]


@pytest.mark.parametrize("blank_default", ["", "   "])
def test_validate_args_empty_or_blank_default(blank_default: str) -> None:
    """Verify empty or whitespace-only default values raise ValueError."""
    with pytest.raises(ValueError, match="default cannot be empty"):
        validate_ask_user_args("Which file?", ["a.py"], blank_default)


def test_validate_args_default_must_be_an_option() -> None:
    """Verify a default that is not one of the options is rejected."""
    with pytest.raises(ValueError, match="default must be one of the options"):
        validate_ask_user_args("Which file?", ["a.py", "b.py"], "c.py")

    # Case and whitespace must match exactly: the UI highlights the option as-is.
    with pytest.raises(ValueError, match="default must be one of the options"):
        validate_ask_user_args("Which file?", ["a.py"], " a.py")


def test_validate_args_validates_question_before_options_and_default() -> None:
    """Verify question errors take precedence when several arguments are invalid."""
    with pytest.raises(TypeError, match="question must be a string"):
        validate_ask_user_args(123, [], "missing")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="question cannot be empty"):
        validate_ask_user_args("   ", "not-a-list", "missing")  # type: ignore[arg-type]
