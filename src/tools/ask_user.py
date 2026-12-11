"""Schema and validation for the ``ask_user`` tool (#57).

The tool itself does not talk to the user: like ``spawn_agent``, the agent
yields an event for it and the UI answers. This module only defines the schema
the model sees and the validation of its arguments, so the tool registry, the
agent and the UI agree on the same shape.
"""

from collections.abc import Sequence
from typing import Any

SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "ask_user",
        "description": (
            "Ask the user a clarifying question when the request is ambiguous and "
            "guessing would risk doing the wrong thing. Provide the question, a list "
            "of suggested options, and the option to use when the user confirms "
            "without choosing. The CLI shows the question and the options and waits "
            "for the answer, which is returned as the tool result. Do not use it for "
            "details you can find out yourself by reading the code or running a command."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The clarifying question to ask the user.",
                },
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Suggested answers the user can pick from. The user can "
                        "always type a custom answer instead."
                    ),
                },
                "default": {
                    "type": "string",
                    "description": (
                        "The answer used when the user confirms without choosing. "
                        "Must be one of the options."
                    ),
                },
            },
            "required": ["question", "options", "default"],
        },
    },
}

MAX_OPTIONS = 10


def validate_ask_user_args(
    question: str,
    options: Sequence[str],
    default: str,
) -> tuple[str, tuple[str, ...], str]:
    """Validate and normalize arguments passed to ``ask_user``.

    Args:
        question: The clarifying question to ask the user.
        options: Suggested answers the user can pick from.
        default: The answer used when the user confirms without choosing.

    Returns:
        A tuple of the validated question, the options as a tuple, and the default.

    Raises:
        TypeError: If any argument has the wrong type, or an option is not a string.
        ValueError: If the question or default is empty, if there are no options,
            if there are more than MAX_OPTIONS, or if the default is not an option.
    """
    if not isinstance(question, str):
        raise TypeError("question must be a string")
    if not question.strip():
        raise ValueError("question cannot be empty or whitespace-only")

    if isinstance(options, (str, bytes)) or not isinstance(options, Sequence):
        raise TypeError("options must be a list of strings")
    if not options:
        raise ValueError("options must contain at least one option")
    if len(options) > MAX_OPTIONS:
        raise ValueError(f"options cannot have more than {MAX_OPTIONS} entries")
    for option in options:
        if not isinstance(option, str):
            raise TypeError("options must only contain strings")
        if not option.strip():
            raise ValueError("options cannot contain empty or whitespace-only entries")

    if not isinstance(default, str):
        raise TypeError("default must be a string")
    if not default.strip():
        raise ValueError("default cannot be empty or whitespace-only")
    if default not in options:
        raise ValueError("default must be one of the options")

    return question, tuple(options), default
